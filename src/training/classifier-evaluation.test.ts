import { describe, expect, test } from 'bun:test';
import {
	baselineEvaluationBlock,
	buildClassifierEvaluationResult,
	classificationPartitionReport,
	combineEvaluationBlocks,
	makeEvaluationBlock,
	validateClassifierEvaluation
} from './classifier-evaluation';

describe('partition classifier evaluation', () => {
	test('aligns and scatters rows, reports unseen truth, and owns returned buffers', () => {
		const labels = ['no', 'yes', 'absent'];
		const first = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([2, 0]),
			partitionIndex: 0,
			truth: ['yes', 'no'],
			predictions: ['no', 'yes'],
			fittedLabels: ['yes', 'no'],
			classLabels: labels,
			positiveLabel: null,
			probabilities: new Float64Array([0.2, 0.8, 0.7, 0.3]),
			probabilitySource: 'native'
		});
		const second = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([1]),
			partitionIndex: 1,
			truth: ['absent'],
			predictions: ['yes'],
			fittedLabels: ['yes', 'no'],
			classLabels: labels,
			positiveLabel: null,
			probabilities: new Float64Array([0.9, 0.1]),
			probabilitySource: 'native'
		});
		const pooled = combineEvaluationBlocks([first, second], 3);
		expect([...pooled.sourceRowIndex]).toEqual([0, 1, 2]);
		expect([...pooled.trueIndex]).toEqual([0, 2, 1]);
		expect([...pooled.probabilities!]).toEqual([0.3, 0.7, 0, 0.1, 0.9, 0, 0.8, 0.2, 0]);
		const report = classificationPartitionReport(pooled, labels, null);
		expect([...report.confusionMatrix]).toEqual([0, 1, 0, 1, 0, 0, 0, 1, 0]);
		expect(report.unseenLabels).toEqual(['absent']);
		expect(report.logLoss).toEqual({ available: false, reason: 'unseen-validation-labels' });
		const result = buildClassifierEvaluationResult(
			{ outputs: true, reports: true },
			labels,
			[first, second],
			[],
			[]
		);
		expect([...result.outputs!.partitionIndex]).toEqual([0, 1, 0]);
		const copy = structuredClone(result, { transfer: [result.outputs!.trueIndex.buffer] });
		expect(first.trueIndex.byteLength).toBeGreaterThan(0);
		expect(result.reports!.pooled.confusionMatrix.byteLength).toBeGreaterThan(0);
		expect([...copy.outputs!.trueIndex]).toEqual([0, 2, 1]);
	});
	test('keeps binary margin coverage across mixed probability availability', () => {
		const common = {
			classLabels: [0, 1],
			positiveLabel: 0,
			partitionIndex: 0,
			sourceRowIndex: new Uint32Array([0, 1]),
			truth: [0, 1],
			predictions: [0, 1],
			fittedLabels: [0, 1],
			decisionScores: new Float64Array([-2, 1]),
			decisionPositiveLabel: 1
		} as const;
		const a = makeEvaluationBlock({
			...common,
			probabilities: new Float64Array([0.8, 0.2, 0.2, 0.8]),
			probabilitySource: 'platt'
		});
		const b = makeEvaluationBlock({
			...common,
			partitionIndex: 1,
			sourceRowIndex: new Uint32Array([2, 3])
		});
		const pooled = combineEvaluationBlocks([a, b], 2);
		expect([...pooled.positiveScores!]).toEqual([2, -1, 2, -1]);
		expect(pooled.probabilities).toBeUndefined();
		expect(pooled.rankingScoreSource).toBe('decision-function');
		expect(classificationPartitionReport(a, [0, 1], 0).logLoss.available).toBe(true);
		const report = classificationPartitionReport(pooled, [0, 1], 0);
		expect(report.logLoss).toEqual({ available: false, reason: 'probabilities-unavailable' });
		expect(report.rocAuc.available).toBe(true);
	});
	test('ranks tied exposed probability scores without renormalizing them', () => {
		const block = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([0, 1]),
			partitionIndex: 0,
			truth: [1, 0],
			predictions: [0, 0],
			fittedLabels: [0, 1],
			classLabels: [0, 1],
			positiveLabel: 1,
			probabilities: new Float64Array([
				0.8394860006292479, 0.16051399937075192, 0.839486000629248, 0.16051399937075192
			]),
			probabilitySource: 'native'
		});
		expect(block.positiveScores![0]).toBe(block.positiveScores![1]);
		const report = classificationPartitionReport(block, [0, 1], 1);
		expect(report.rocAuc).toEqual({ available: true, value: 0.5 });
		expect(report.averagePrecision).toEqual({ available: true, value: 0.5 });
		expect(report.rankingScoreSource).toBe('probability');
		expect(report.probabilitySource).toBe('native');
		expect(report.logLoss.available).toBe(true);
		expect(report.brierScore.available).toBe(true);
	});
	test('computes count metrics from unrounded class counts', () => {
		const block = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([0, 1, 2, 3, 4]),
			partitionIndex: 0,
			truth: [0, 0, 0, 1, 1],
			predictions: [0, 0, 1, 0, 1],
			fittedLabels: [0, 1],
			classLabels: [0, 1],
			positiveLabel: 1
		});
		const report = classificationPartitionReport(block, [0, 1], 1);
		expect([...report.confusionMatrix]).toEqual([2, 1, 1, 1]);
		expect(report.balancedAccuracy).toBeCloseTo((2 / 3 + 1 / 2) / 2, 12);
		expect(report.macroF1).toBeCloseTo((4 / 6 + 2 / 4) / 2, 12);
		if (!report.matthewsCorrelation.available) throw new Error('Expected MCC');
		expect(report.matthewsCorrelation.value).toBeCloseTo(1 / 6, 12);
		const zero = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([0, 1]),
			partitionIndex: 0,
			truth: [0, 1],
			predictions: [0, 0],
			fittedLabels: [0, 1],
			classLabels: [0, 1],
			positiveLabel: 1
		});
		expect(classificationPartitionReport(zero, [0, 1], 1).matthewsCorrelation).toEqual({
			available: true,
			value: 0
		});
	});
	test('baselines tie-break by axis and stratified draws are deterministic', () => {
		const args = [
			0,
			new Uint32Array([0, 1]),
			new Uint32Array([1, 0, 1]),
			new Uint32Array([4, 2, 3]),
			['a', 'b'],
			'b',
			7
		] as const;
		const a = baselineEvaluationBlock('most-frequent', ...args);
		expect([...a.predictedIndex]).toEqual([0, 0, 0]);
		const b = baselineEvaluationBlock('stratified', ...args),
			c = baselineEvaluationBlock('stratified', ...args);
		expect([...b.predictedIndex]).toEqual([...c.predictedIndex]);
		// Independent xorshift replay produces draws 0.3166603441, 0.9849819674,
		// 0.6127366109 in ascending source-row order 2, 3, 4.
		expect([...b.predictedIndex]).toEqual([1, 0, 1]);
		const forward = buildClassifierEvaluationResult(
			{ baselines: ['most-frequent', 'stratified'] },
			['a', 'b'],
			[],
			[],
			[
				{ strategy: 'most-frequent', blocks: [a] },
				{ strategy: 'stratified', blocks: [b] }
			]
		);
		const reverse = buildClassifierEvaluationResult(
			{ baselines: ['stratified', 'most-frequent'] },
			['a', 'b'],
			[],
			[],
			[
				{ strategy: 'stratified', blocks: [b] },
				{ strategy: 'most-frequent', blocks: [a] }
			]
		);
		expect(forward.baselines![0]!.pooled.confusionMatrix).toEqual(
			reverse.baselines![1]!.pooled.confusionMatrix
		);
		expect(forward.baselines![1]!.pooled.confusionMatrix).toEqual(
			reverse.baselines![0]!.pooled.confusionMatrix
		);
		expect([...b.probabilityRow!]).toEqual([0.5, 0.5]);
	});
	test('checks cancellation during baseline rows, partitions and strategies', () => {
		const signalAt = (limit: number) => {
			let reads = 0;
			return {
				get aborted() {
					return ++reads >= limit;
				}
			} as AbortSignal;
		};
		const rows = new Uint32Array([0, 1]);
		expect(() =>
			baselineEvaluationBlock('stratified', 0, rows, rows, rows, [0, 1], 1, 0, signalAt(1))
		).toThrow('cancelled');
		const a = baselineEvaluationBlock('most-frequent', 0, rows, rows, rows, [0, 1], 1);
		const b = baselineEvaluationBlock(
			'stratified',
			1,
			rows,
			rows,
			new Uint32Array([2, 3]),
			[0, 1],
			1
		);
		const baselines = [
			{ strategy: 'most-frequent' as const, blocks: [a, b] },
			{ strategy: 'stratified' as const, blocks: [a, b] }
		];
		for (const limit of [4, 12])
			expect(() =>
				buildClassifierEvaluationResult(
					{ baselines: ['most-frequent', 'stratified'] },
					[0, 1],
					[],
					[],
					baselines,
					signalAt(limit)
				)
			).toThrow('cancelled');
	});
	test('one-label reports and options', () => {
		const block = makeEvaluationBlock({
			sourceRowIndex: new Uint32Array([0]),
			partitionIndex: 0,
			truth: ['a'],
			predictions: ['a'],
			fittedLabels: ['a'],
			classLabels: ['a'],
			positiveLabel: null,
			probabilities: new Float64Array([1]),
			probabilitySource: 'leaf-frequency'
		});
		const r = classificationPartitionReport(block, ['a'], null);
		expect(r.rocAuc).toEqual({ available: false, reason: 'undefined-for-validation-classes' });
		expect(r.averagePrecision).toEqual(r.rocAuc);
		expect(r.brierScore).toEqual({ available: true, value: 0 });
		expect('rankingScoreSource' in r).toBe(false);
		expect(validateClassifierEvaluation({}, ['a', 'b'])).toBe('b');
		expect(() =>
			validateClassifierEvaluation({ baselines: ['stratified', 'stratified'] }, ['a', 'b'])
		).toThrow();
	});
	test('empty options do not examine partition inputs', () => {
		const result = buildClassifierEvaluationResult({}, ['a', 'b'], [], [], []);
		expect(result).toEqual({ classLabels: ['a', 'b'], positiveLabel: 'b' });
		expect(() =>
			validateClassifierEvaluation({ positiveLabel: 'missing' }, ['a', 'b'])
		).toThrow();
	});
});
