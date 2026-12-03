import { describe, expect, test } from 'bun:test';
import { evaluateClassification, evaluateClassificationInternal } from './classification-report';
import { averagePrecisionScore, rankBinary, rocAucScore } from './ranking';
import {
	brierScoreLoss,
	f1Score,
	logLoss,
	matthewsCorrelationCoefficient,
	perClassClassificationScores,
	precisionScore,
	recallScore
} from './classification';
import { classificationDiagnostics } from './diagnostics';
import { createTrainingClient } from '../training';

describe('classification reports', () => {
	test('evaluates a fitted one-class tree with known and unseen truths', async () => {
		const run = createTrainingClient().train({
			algorithm: 'decision-tree-classifier',
			classLabels: ['A'],
			data: {
				sampleCount: 2,
				featureCount: 1,
				targetCount: 1,
				batches: (async function* () {
					yield {
						rowCount: 2,
						features: new Float64Array([0, 1]),
						targets: new Float64Array([0, 0])
					};
				})()
			}
		});
		const model = (await run.result).model;
		const predictions = model.predict([[2], [3]]),
			probabilities = model.predictProba([[2], [3]]);
		const base = {
			task: 'single-label' as const,
			classes: model.classes_,
			yPred: predictions,
			probabilities: Float64Array.from({ length: probabilities.size }, (_, i) =>
				Number(probabilities.iget(i))
			),
			probabilitySource: 'leaf-frequency' as const,
			completeMetrics: true
		};
		const known = evaluateClassification({ ...base, yTrue: ['A', 'A'] });
		if (known.task !== 'binary') throw new Error('Expected binary report');
		expect(known.positiveLabel).toBe('A');
		expect([...known.confusionMatrix]).toEqual([2]);
		expect(known.averagePrecision).toEqual({ available: true, value: 1 });
		expect(known.rocAuc).toEqual({
			available: false,
			reason: 'undefined-for-validation-classes'
		});
		const unseen = evaluateClassification({ ...base, yTrue: ['A', 'B'] });
		if (unseen.task !== 'binary') throw new Error('Expected binary report');
		expect([...unseen.confusionMatrix]).toEqual([1, 0, 1, 0]);
		expect(unseen.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		expect(unseen.rocAuc).toEqual({ available: false, reason: 'unseen-validation-labels' });
	});
	test('shares counts with diagnostics in either label order', () => {
		const yTrue = ['z', 'z', 'a', 'a'],
			yPred = ['z', 'a', 'a', 'a'];
		for (const classes of [
			['z', 'a'],
			['a', 'z']
		]) {
			const diagnostics = classificationDiagnostics(yTrue, yPred, classes);
			const report = evaluateClassification({
				task: 'single-label',
				classes,
				yTrue,
				yPred,
				positiveLabel: 'a'
			});
			if (report.task !== 'binary') throw new Error('Expected binary report');
			expect(report.confusionMatrix).toEqual(diagnostics.confusionMatrix);
			expect(report.support).toEqual(diagnostics.support);
			expect(report.f1).toBeCloseTo(0.8, 12);
			expect(diagnostics.f1).toBeCloseTo((2 / 3 + 4 / 5) / 2, 12);
			expect([...diagnostics.predictedCount]).toEqual(classes[0] === 'z' ? [1, 3] : [3, 1]);
		}
	});
	test('binary and multiclass formulas agree for a two-class matrix', () => {
		const yTrue = [0, 0, 0, 1, 1],
			yPred = [0, 0, 1, 0, 1];
		const report = evaluateClassification({
			task: 'single-label',
			classes: [0, 1],
			yTrue,
			yPred
		});
		if (report.task !== 'binary') throw new Error('Expected binary report');
		expect(report.matthewsCorrelation).toBeCloseTo(
			matthewsCorrelationCoefficient(yTrue, yPred),
			12
		);
		const binaryBrier = brierScoreLoss([0, 1], [0.25, 0.75]);
		const unscaledTwoColumnBrier =
			((0.75 - 1) ** 2 + 0.25 ** 2 + 0.25 ** 2 + (0.75 - 1) ** 2) / 2;
		expect(unscaledTwoColumnBrier).toBeCloseTo(2 * binaryBrier, 12);
	});
	test('binary metrics and ranking use positive-vs-rest counts', () => {
		const report = evaluateClassification({
			task: 'single-label',
			classes: ['A', 'B'],
			yTrue: ['A', 'B', 'B', 'A'],
			yPred: ['A', 'B', 'A', 'B'],
			probabilities: new Float64Array([0.8, 0.2, 0.2, 0.8, 0.6, 0.4, 0.3, 0.7]),
			probabilitySource: 'native',
			completeMetrics: true
		});
		if (report.task !== 'binary') throw new Error('Expected binary report');
		expect(report.accuracy).toBe(0.5);
		expect(report.precision).toBe(0.5);
		expect(report.recall).toBe(0.5);
		expect(report.f1).toBe(0.5);
		expect(report.trueNegativeRate).toBe(0.5);
		expect(report.truePositiveRate).toBe(0.5);
		expect(report.falsePositiveRate).toBe(0.5);
		expect(report.falseNegativeRate).toBe(0.5);
		expect(report.matthewsCorrelation).toBe(0);
		expect(report.logLoss.available && report.logLoss.value).toBeCloseTo(
			-(2 * Math.log(0.8) + Math.log(0.4) + Math.log(0.3)) / 4,
			12
		);
		expect(report.brierScore.available && report.brierScore.value).toBeCloseTo(0.2325, 12);
		expect(report.rocAuc.available && report.rocAuc.value).toBeCloseTo(0.75, 12);
		expect(report.averagePrecision.available && report.averagePrecision.value).toBeCloseTo(
			5 / 6,
			12
		);
	});
	test('unseen truth is sorted and changes report MCC without changing full-matrix MCC', () => {
		const input = {
			task: 'single-label' as const,
			classes: ['A', 'B'],
			yTrue: ['A', 'C'],
			yPred: ['A', 'B'],
			completeMetrics: true
		};
		const result = evaluateClassification(input);
		if (result.task !== 'binary') throw new Error('Expected binary report');
		expect(result.unseenLabels).toEqual(['C']);
		expect(result.matthewsCorrelation).toBe(0);
		expect(matthewsCorrelationCoefficient(input.yTrue, input.yPred)).toBe(0.5);
		expect(result.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		const mixed = [2, '2', true, 'true', 10] as const;
		const one = evaluateClassification({
			task: 'single-label',
			classes: ['A', 'B'],
			yTrue: mixed,
			yPred: ['A', 'A', 'A', 'A', 'A']
		});
		const two = evaluateClassification({
			task: 'single-label',
			classes: ['A', 'B'],
			yTrue: [...mixed].reverse(),
			yPred: ['A', 'A', 'A', 'A', 'A']
		});
		if (one.task === 'multi-label' || two.task === 'multi-label')
			throw new Error('Expected single-label reports');
		expect(one.unseenLabels).toEqual([true, 2, 10, '2', 'true']);
		expect(two.unseenLabels).toEqual(one.unseenLabels);
		expect(two.confusionMatrix).toEqual(one.confusionMatrix);
	});
	test('multi-label exact match differs from element-wise match', () => {
		const base = {
			task: 'multi-label' as const,
			classes: [0, 1],
			yTrue: new Uint8Array([0, 0, 0, 0])
		};
		const one = evaluateClassification({ ...base, yPred: new Uint8Array([1, 1, 0, 0]) });
		const two = evaluateClassification({ ...base, yPred: new Uint8Array([1, 0, 0, 1]) });
		if (one.task !== 'multi-label' || two.task !== 'multi-label')
			throw new Error('Expected multi-label reports');
		expect(one.labelConfusion).toEqual(two.labelConfusion);
		expect(one.labelAccuracy).toBe(two.labelAccuracy);
		expect(one.accuracy).toBe(0.5);
		expect(two.accuracy).toBe(0);
	});
	test('one-label multi-label ranking uses the only probability column', () => {
		const report = evaluateClassification({
			task: 'multi-label',
			classes: ['A'],
			yTrue: new Uint8Array([1, 0, 1, 0]),
			yPred: new Uint8Array([1, 0, 1, 0]),
			probabilities: new Float64Array([0.9, 0.8, 0.4, 0.1]),
			completeMetrics: true
		});
		if (report.task !== 'multi-label') throw new Error('Expected multi-label report');
		expect(report.rocAuc.available && report.rocAuc.value).toBeCloseTo(0.75);
		expect(report.averagePrecision.available && report.averagePrecision.value).toBeCloseTo(
			5 / 6
		);
		if (!report.rocAucPerLabel.available || !report.averagePrecisionPerLabel.available)
			throw new Error('Expected per-label ranking metrics');
		expect(report.rocAucPerLabel.value[0]).toBeCloseTo(0.75);
		expect(report.averagePrecisionPerLabel.value[0]).toBeCloseTo(5 / 6);

		const allNegative = evaluateClassification({
			task: 'multi-label',
			classes: ['A'],
			yTrue: new Uint8Array([0, 0]),
			yPred: new Uint8Array([0, 0]),
			probabilities: new Float64Array([0.9, 0.1]),
			completeMetrics: true
		});
		expect(allNegative.rocAuc).toEqual({
			available: false,
			reason: 'undefined-for-validation-classes'
		});
		expect(allNegative.averagePrecision).toEqual({
			available: false,
			reason: 'undefined-for-validation-classes'
		});
		expect(() => rankBinary(new Uint8Array([1]), new Float64Array([NaN]))).toThrow();
	});
	test('perfect multiclass and multi-label predictions cover every metric', () => {
		// Hand-checked identity fixtures; each probability column perfectly separates its class.
		const multi = evaluateClassification({
			task: 'single-label',
			classes: ['A', 'B', 'C'],
			yTrue: ['A', 'B', 'C'],
			yPred: ['A', 'B', 'C'],
			probabilities: new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
			probabilitySource: 'native',
			completeMetrics: true
		});
		if (multi.task !== 'multiclass') throw new Error('Expected multiclass report');
		for (const score of [
			multi.accuracy,
			multi.precision,
			multi.recall,
			multi.f1,
			multi.matthewsCorrelation
		])
			expect(score).toBeCloseTo(1, 12);
		for (const values of [
			multi.precisionPerClass,
			multi.recallPerClass,
			multi.f1PerClass,
			multi.truePositiveRate,
			multi.trueNegativeRate
		])
			expect([...values]).toEqual([1, 1, 1]);
		for (const values of [multi.falsePositiveRate, multi.falseNegativeRate])
			expect([...values]).toEqual([0, 0, 0]);
		expect(multi.brierScore).toEqual({ available: true, value: 0 });
		expect(multi.logLoss.available && multi.logLoss.value).toBeCloseTo(0, 12);
		expect(multi.rocAuc).toEqual({ available: true, value: 1 });
		expect(multi.averagePrecision).toEqual({ available: true, value: 1 });
		const labels = evaluateClassification({
			task: 'multi-label',
			classes: ['A', 'B'],
			yTrue: new Uint8Array([1, 0, 0, 1]),
			yPred: new Uint8Array([1, 0, 0, 1]),
			probabilities: new Float64Array([1, 0, 0, 1]),
			completeMetrics: true
		});
		if (labels.task !== 'multi-label') throw new Error('Expected multi-label report');
		for (const score of [
			labels.accuracy,
			labels.labelAccuracy,
			labels.precision,
			labels.recall,
			labels.f1,
			labels.matthewsCorrelation
		])
			expect(score).toBeCloseTo(1, 12);
		for (const values of [
			labels.truePositiveRate,
			labels.trueNegativeRate,
			labels.precisionPerLabel,
			labels.recallPerLabel,
			labels.f1PerLabel
		])
			expect([...values]).toEqual([1, 1]);
		for (const values of [labels.falsePositiveRate, labels.falseNegativeRate])
			expect([...values]).toEqual([0, 0]);
		expect(labels.brierScore).toEqual({ available: true, value: 0 });
		expect(labels.logLoss.available && labels.logLoss.value).toBeCloseTo(0, 12);
		expect(labels.rocAuc).toEqual({ available: true, value: 1 });
		expect(labels.averagePrecision).toEqual({ available: true, value: 1 });
	});
	test('ranking ties, singleton and tiers', () => {
		expect(rocAucScore([0, 1], new Float64Array([1, 1]), { labels: [0, 1] })).toBe(0.5);
		expect(averagePrecisionScore([1, 1], new Float64Array([1, 1]), { labels: [0, 1] })).toBe(1);
		const one = evaluateClassification({
			task: 'single-label',
			classes: ['A'],
			yTrue: ['A'],
			yPred: ['A'],
			probabilities: new Float64Array([1]),
			probabilitySource: 'native',
			completeMetrics: true
		});
		if (one.task !== 'binary') throw new Error('Expected binary report');
		expect(one.rocAuc).toEqual({
			available: false,
			reason: 'undefined-for-validation-classes'
		});
		expect(one.averagePrecision).toEqual({ available: true, value: 1 });
		const omitted = evaluateClassification({
			task: 'single-label',
			classes: ['A'],
			yTrue: ['A'],
			yPred: ['A']
		});
		expect(omitted.rocAuc).toEqual({ available: false, reason: 'not-requested' });
	});
	test('scoring subsets and caller-owned structural tensors', () => {
		expect(f1Score(['A', 'B'], ['A', 'A'], { labels: ['A'], average: 'macro' })).toBeCloseTo(
			2 / 3,
			12
		);
		expect(precisionScore(['A', 'B'], ['A', 'A'], { labels: ['A'], average: 'macro' })).toBe(
			0.5
		);
		expect(recallScore(['A', 'B'], ['A', 'A'], { labels: ['A'], average: 'macro' })).toBe(1);
		const perClass = perClassClassificationScores(['A', 'B'], ['A', 'A'], { labels: ['A'] });
		expect([...perClass.precision]).toEqual([0.5]);
		expect([...perClass.recall]).toEqual([1]);
		expect(
			rocAucScore([0, 1], new Float64Array([0.1, 0.9]), { labels: [0, 1], average: 'none' })
		).toEqual(new Float32Array([1]));
		const tensor = (values: number[]) => ({
			shape: [2, 2],
			ndim: 2,
			size: 4,
			iget: (i: number) => values[i]!
		});
		const truth = tensor([1, 0, 0, 1]),
			probabilities = tensor([0.75, 0.25, 0.25, 0.75]);
		expect(logLoss(truth, probabilities)).toBeCloseTo(-Math.log(0.75), 12);
		expect(brierScoreLoss(truth, probabilities)).toBeCloseTo(0.0625, 12);
		const vector = (values: number[]) => ({
			shape: [values.length],
			ndim: 1,
			size: values.length,
			iget: (i: number) => values[i]!
		});
		expect(logLoss(vector([0, 1]), vector([0.25, 0.75]))).toBeCloseTo(
			logLoss([0, 1], [0.25, 0.75]),
			12
		);
		expect(brierScoreLoss(vector([0, 1]), vector([0.25, 0.75]))).toBeCloseTo(
			brierScoreLoss([0, 1], [0.25, 0.75]),
			12
		);
		expect(
			logLoss(
				[2, 10],
				[
					[0.25, 0.75],
					[0.75, 0.25]
				]
			)
		).toBeCloseTo(-Math.log(0.75), 12);
		expect(() => logLoss([0], [[0.75, 0.25]])).toThrow();
	});
	test('validates inputs before allocation and rejects invalid scores and labels', () => {
		expect(() =>
			evaluateClassification({
				task: 'single-label',
				classes: Array.from({ length: 4097 }, (_, i) => i),
				yTrue: [0],
				yPred: [0]
			})
		).toThrow();
		expect(() =>
			evaluateClassification({
				task: 'single-label',
				classes: [0, 1],
				yTrue: [NaN],
				yPred: [0]
			})
		).toThrow();
		expect(() =>
			evaluateClassification({
				task: 'multi-label',
				classes: [0, 1],
				yTrue: new Uint8Array([2, 0]),
				yPred: new Uint8Array([0, 0])
			})
		).toThrow();
		expect(() =>
			rocAucScore(['A', 'C'], new Float64Array([0, 1]), { labels: ['A', 'B'] })
		).toThrow();
		expect(() =>
			logLoss(
				['A', 'B'],
				[
					[0.8, 0.2],
					[0.2, 0.8]
				],
				{ labels: ['A', 'C'] }
			)
		).toThrow();
		expect(() =>
			logLoss({ shape: [2, 2], ndim: 2, size: 3, iget: () => 1 }, [
				[1, 0],
				[0, 1]
			])
		).toThrow();
		expect(() => logLoss([0], [[0, 0]])).toThrow();
	});
	test('forced ranking, zero-probability preparation and zero denominators', () => {
		const result = evaluateClassification({
			task: 'single-label',
			classes: [0, 1],
			yTrue: [0, 0],
			yPred: [0, 0],
			probabilities: new Float64Array([0, 0, 0, 0]),
			probabilitySource: 'native'
		});
		if (result.task !== 'binary') throw new Error('Expected binary report');
		expect(result.precision).toBe(0);
		expect(result.recall).toBe(0);
		expect(result.f1).toBe(0);
		expect(result.truePositiveRate).toBe(0);
		expect(result.falseNegativeRate).toBe(0);
		expect(result.logLoss.available && result.logLoss.value).toBeCloseTo(Math.log(2), 12);
		const forced = evaluateClassificationInternal(
			{
				task: 'single-label',
				classes: [0, 1],
				yTrue: [0, 1],
				yPred: [0, 1],
				probabilities: new Float64Array([1, 0, 0, 1]),
				probabilitySource: 'native'
			},
			['rocAuc']
		);
		expect(forced.rocAuc).toEqual({ available: true, value: 1 });
		expect(forced.averagePrecision).toEqual({ available: false, reason: 'not-requested' });
	});
});
