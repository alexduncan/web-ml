import { describe, expect, test } from 'bun:test';
import type { NumericTensor } from '../../types';
import { BernoulliNB } from './bernoulli-nb';
import { GaussianNB } from './gaussian-nb';
import { MultinomialNB } from './multinomial-nb';
import {
	logClassPriors,
	logPosteriorRow,
	normaliseLogPriors,
	predictedClassIndex
} from './posterior';

function referenceSoftmax(scores: Float64Array): Float64Array {
	const max = Math.max(...scores);
	const shifted = scores.map((score) => Math.exp(score - max));
	const total = shifted.reduce((sum, value) => sum + value, 0);
	return shifted.map((value) => value / total);
}

function row(tensor: NumericTensor, index: number): Float64Array {
	const width = tensor.shape[1]!;
	return Float64Array.from({ length: width }, (_, c) => Number(tensor.iget(index * width + c)));
}

describe('log-space Naive Bayes posteriors', () => {
	test('distinguishes unsupported, positive-infinite, and finite log-score rows', () => {
		const priors = logClassPriors([0.2, 0, 0.8]);
		expect(priors).toEqual(Float64Array.of(Math.log(0.2), -Infinity, Math.log(0.8)));
		const posterior = new Float64Array(3);
		let scores = [NaN, -Infinity, -Infinity];
		expect(logPosteriorRow(scores, priors, posterior)).toBe(true);
		expect(posterior[0]).toBeCloseTo(Math.log(0.2), 14);
		expect(posterior[1]).toBe(-Infinity);
		expect(posterior[2]).toBeCloseTo(Math.log(0.8), 14);
		expect(predictedClassIndex(scores, priors)).toBe(2);
		expect(predictedClassIndex(scores, logClassPriors([0.5, 0, 0.5]))).toBe(0);

		scores = [NaN, Infinity, Infinity];
		expect(logPosteriorRow(scores, priors, posterior)).toBe(false);
		expect(posterior).toEqual(Float64Array.of(-Infinity, -Math.log(2), -Math.log(2)));
		expect(predictedClassIndex(scores, priors)).toBe(1);

		scores = [-1e300, -Infinity, -1e300];
		expect(logPosteriorRow(scores, priors, posterior)).toBe(false);
		expect(posterior).toEqual(Float64Array.of(-Math.log(2), -Infinity, -Math.log(2)));
		expect(predictedClassIndex(scores, priors)).toBe(0);
	});

	test('uses uniform probabilities for legacy all-zero priors', () => {
		expect(logClassPriors([0, 0])).toEqual(Float64Array.of(0, 0));
		expect(normaliseLogPriors([-Infinity, -Infinity])).toEqual(
			Float64Array.of(-Math.log(2), -Math.log(2))
		);
	});

	test('matches the shifted Gaussian reference after linear densities underflow', () => {
		const model = new GaussianNB({ varSmoothing: 0 }).fitInternal(
			[[-1], [1], [39], [41]],
			['a', 'a', 'b', 'b']
		);
		const inputs = [[25], [200], [-200]];
		const probabilities = model.predictProba(inputs);
		expect(model.unsupportedRows(inputs)).toEqual(Uint8Array.of(0, 0, 0));
		for (const [i, [x]] of inputs.entries()) {
			const joint = Float64Array.of(0, 40).map(
				(mean) => Math.log(0.5) - 0.5 * (Math.log(2 * Math.PI) + (x! - mean) ** 2)
			);
			if (i > 0) expect(joint.every((value) => value < -745)).toBe(true);
			const expected = referenceSoftmax(joint);
			const observed = row(probabilities, i);
			expect(observed).not.toEqual(Float64Array.of(0.5, 0.5));
			for (let c = 0; c < 2; c++)
				expect(Math.abs(observed[c]! - expected[c]!)).toBeLessThan(1e-12);
		}
	});

	test('normalises supported and fallback rows with many small class priors', () => {
		const classCount = 20_000;
		const labels = Array.from({ length: classCount }, (_, index) => index);
		const priors = labels.map((label) => (label === 0 ? 1 : 1e-16));
		const model = new GaussianNB({ priors, varSmoothing: 0 }).fitInternal(
			labels.map(() => [0]),
			labels
		);
		const inputs = [[0], [NaN]];
		expect(model.unsupportedRows(inputs)).toEqual(Uint8Array.of(0, 1));
		const probabilities = model.predictProba(inputs);
		for (let i = 0; i < inputs.length; i++) {
			const [leading, ...tail] = row(probabilities, i);
			const total = tail.reduce((sum, probability) => sum + probability, 0) + leading!;
			expect(Math.abs(total - 1)).toBeLessThanOrEqual(1e-12);
		}
	});

	test('preserves Gaussian zeros through JSON and reports a NaN row as unsupported', () => {
		const model = new GaussianNB({ priors: [1, 0] }).fitInternal(
			[[0], [1], [100], [101]],
			['a', 'a', 'b', 'b']
		);
		const inputs = [[100], [NaN]];
		const restored = GaussianNB.fromJSON(
			JSON.parse(JSON.stringify(model)) as Record<string, unknown>
		);
		for (const fit of [model, restored]) {
			expect(fit.predict(inputs)).toEqual(['a', 'a']);
			expect(fit.predictProba(inputs).toArray()).toEqual([
				[1, 0],
				[1, 0]
			]);
			expect(fit.predictLogProba(inputs).toArray()).toEqual([
				[0, -Infinity],
				[0, -Infinity]
			]);
			expect(fit.predictJointLogProba(inputs).iget(1)).toBe(-Infinity);
			expect(fit.predictJointLogProba(inputs).iget(3)).toBe(-Infinity);
			expect(fit.unsupportedRows(inputs)).toEqual(Uint8Array.of(0, 1));
		}
	});

	test('falls back to discrete priors and applies an existing decision threshold', () => {
		const data = [
			[1, 0],
			[0, 1]
		];
		const inputs = [[1, 1]];
		const uniform = new MultinomialNB({ alpha: 0 }).fitInternal(data, ['a', 'b']);
		expect(uniform.predictProba(inputs).toArray()).toEqual([[0.5, 0.5]]);
		expect(uniform.predict(inputs)).toEqual(['a']);
		for (const Model of [BernoulliNB, MultinomialNB]) {
			const fit = new Model({ alpha: 0, classPrior: [0.2, 0.8] }).fitInternal(data, [
				'a',
				'b'
			]);
			expect(fit.unsupportedRows(inputs)).toEqual(Uint8Array.of(1));
			const probabilities = fit.predictProba(inputs);
			expect(Number(probabilities.iget(0))).toBeCloseTo(0.2, 14);
			expect(Number(probabilities.iget(1))).toBeCloseTo(0.8, 14);
			expect(fit.predict(inputs)).toEqual(['b']);
			fit.decisionThreshold = 0.9;
			expect(fit.predict(inputs)).toEqual(['a']);
		}
	});

	for (const Model of [BernoulliNB, MultinomialNB]) {
		test(`${Model.name} preserves impossible feature events and class priors in JSON text`, () => {
			for (const classPrior of [null, [1, 0]]) {
				const data =
					Model === BernoulliNB
						? [[0], [1]]
						: [
								[1, 0],
								[0, 1]
							];
				const fit = new Model({ alpha: 0, classPrior }).fitInternal(data, ['a', 'b']);
				const restored = Model.fromJSON(
					JSON.parse(JSON.stringify(fit)) as Record<string, unknown>
				);
				expect(restored.predict([data[1]!])).toEqual([classPrior === null ? 'b' : 'a']);
				expect(restored.predict(data)).toEqual(fit.predict(data));
				expect(restored.predictProba(data).toArray()).toEqual(
					fit.predictProba(data).toArray()
				);
				expect(restored.predictProba([data[1]!]).toArray()).toEqual([
					classPrior === null ? [0, 1] : [1, 0]
				]);
				expect(restored.featureLogProb_!.toArray()).toEqual(fit.featureLogProb_!.toArray());
				expect(restored.classLogPrior_!.iget(1)).toBe(
					classPrior === null ? Math.log(0.5) : -Infinity
				);
				if (classPrior !== null)
					expect(restored.unsupportedRows([data[1]!])).toEqual(Uint8Array.of(1));
				expect(() =>
					Model.fromJSON({ ...fit.toJSON(), featureLogProb: [['invalid']] })
				).toThrow(
					new Error(`${Model.name} state field featureLogProb must contain numbers`)
				);
			}
		});
	}

	test('keeps the stored nonzero log prior of an older MultinomialNB save', () => {
		const fit = new MultinomialNB({ alpha: 0 }).fitInternal(
			[
				[1, 0],
				[0, 1]
			],
			['a', 'b']
		);
		const restored = MultinomialNB.fromJSON({
			...fit.toJSON(),
			classLogPrior: [Math.log(1e-15), 0]
		});
		expect(restored.classLogPrior_!.iget(0)).toBe(Math.log(1e-15));
		expect(restored.predict([[1, 0]])).toEqual(['a']);
		expect(restored.predictProba([[1, 0]]).toArray()).toEqual([[1, 0]]);
	});

	test('validates negative, NaN and all-zero priors on each direct fit', () => {
		for (const [priors, message] of [
			[[-1, 2], 'must contain only finite non-negative numbers.'],
			[[NaN, 1], 'must contain only finite non-negative numbers.'],
			[[0, 0], 'must contain at least one positive value for the observed classes.']
		] as const) {
			for (const [model, option] of [
				[new GaussianNB({ priors }), 'priors'],
				[new BernoulliNB({ classPrior: priors }), 'classPrior'],
				[new MultinomialNB({ classPrior: priors }), 'classPrior']
			] as const)
				expect(() => model.fitInternal([[0], [1]], ['a', 'b'])).toThrow(
					new Error(`${option} ${message}`)
				);
		}
	});

	test('keeps ordinary probabilities within tolerance of the previous floored formula', () => {
		const data = [
			[1, 1],
			[2, 1],
			[3, 0],
			[0, 3],
			[0, 5]
		];
		const labels = ['a', 'a', 'a', 'b', 'b'];
		for (const fitPrior of [true, false]) {
			const gaussian = new GaussianNB().fitInternal(data, labels);
			const bernoulli = new BernoulliNB({ fitPrior }).fitInternal(data, labels);
			const multinomial = new MultinomialNB({ fitPrior }).fitInternal(data, labels);
			const discrete = (model: BernoulliNB | MultinomialNB) =>
				Float64Array.from({ length: 2 }, (_, c) =>
					Math.exp(Number(model.classLogPrior_!.iget(c)))
				);
			for (const [model, priors] of [
				[
					gaussian,
					Float64Array.from({ length: 2 }, (_, c) =>
						Number(gaussian.classPrior_!.iget(c))
					)
				],
				[bernoulli, discrete(bernoulli)],
				[multinomial, discrete(multinomial)]
			] as const) {
				const probabilities = model.predictProba(data);
				const logs = model.predictLogProba(data);
				const joints = model.predictJointLogProba(data);
				const predictions = model.predict(data);
				for (let i = 0; i < data.length; i++) {
					const joint = row(joints, i);
					const oldJoint = joint.map(
						(score, c) => score - Math.log(priors[c]!) + Math.log(priors[c]! + 1e-15)
					);
					const previous = referenceSoftmax(oldJoint);
					const actual = row(probabilities, i);
					const logProba = row(logs, i);
					expect(Math.abs(actual[0]! + actual[1]! - 1)).toBeLessThan(1e-12);
					expect(predictions[i]).toBe(
						model.classes_[oldJoint[1]! > oldJoint[0]! ? 1 : 0]
					);
					expect(predictions[i]).toBe(model.classes_[joint[1]! > joint[0]! ? 1 : 0]);
					for (let c = 0; c < 2; c++) {
						expect(Math.abs(previous[c]! - actual[c]!)).toBeLessThan(1e-12);
						if (actual[c]! > 0)
							expect(Math.abs(Math.log(actual[c]!) - logProba[c]!)).toBeLessThan(
								1e-12
							);
					}
				}
			}
		}
	});
});
