import 'fake-indexeddb/auto';
import { beforeAll, expect, test } from 'bun:test';
import {
	ArrayDatasetProvider,
	bayesianCorrelatedTTest,
	correctedResampledTTest,
	createPartitionPlan,
	crossValidate,
	nestedCrossValidate,
	pairedPartitionScores,
	type CrossValidationResult,
	type NestedCrossValidationResult
} from '../../index';
import { TrainingError } from './errors';

const targets = Float64Array.from({ length: 14 }, (_, row) => Number(row >= 7));
const features = Float64Array.from(targets, (_, row) => (row * 5) % targets.length);
const data = new ArrayDatasetProvider(targets.length, 1, 1, features, targets);
const kFold = createPartitionPlan({
	kind: 'k-fold',
	task: 'classification',
	targets,
	folds: 3,
	randomState: 7
});
let a: CrossValidationResult<'decision-tree-classifier'>;
let b: CrossValidationResult<'gaussian-nb'>;
let nested: NestedCrossValidationResult<'decision-tree-classifier'>;

beforeAll(async () => {
	a = await crossValidate({
		algorithm: 'decision-tree-classifier',
		data,
		scoring: 'accuracy',
		partitions: kFold
	}).result;
	b = await crossValidate({
		algorithm: 'gaussian-nb',
		data,
		scoring: 'accuracy',
		partitions: kFold
	}).result;
	nested = await nestedCrossValidate({
		algorithm: 'decision-tree-classifier',
		data,
		scoring: 'accuracy',
		outerFolds: 3,
		innerFolds: 2,
		randomState: 7,
		searchSpace: { maxDepth: { kind: 'categorical', values: [3] } },
		strategy: { kind: 'random-search', nTrials: 1 }
	}).result;
}, 15_000);

test('pairs fixed-CV scores in fold order and feeds both comparison tests', () => {
	const reverse = Object.freeze([...b.folds].reverse());
	expect(new Set(b.folds.map((fold) => fold.score)).size).toBeGreaterThan(1);
	const pair = pairedPartitionScores(a, { ...b, folds: reverse });
	expect(pair.scoresA).toEqual(Float64Array.from(a.folds, (fold) => fold.score));
	expect(pair.scoresB).toEqual(Float64Array.from(b.folds, (fold) => fold.score));
	expect(pair.partitionKey).toBe(kFold.partitionKey);
	expect(pair.testFraction).toBe(1 / kFold.folds);
	expect(reverse.map((fold) => fold.foldIndex)).toEqual([2, 1, 0]);
	const { scoresA, scoresB, testFraction } = pair;
	expect(() => correctedResampledTTest(scoresA, scoresB, { testFraction })).not.toThrow();
	expect(() =>
		bayesianCorrelatedTTest(scoresA, scoresB, { testFraction, rope: 0.01 })
	).not.toThrow();
	scoresA[0] = -1;
	expect(a.folds[0]!.score).not.toBe(-1);
});

test('pairs nested scores from matching partitions', () => {
	const pair = pairedPartitionScores(nested, nested);
	expect(pair.scoresA).toEqual(pair.scoresB);
	expect(pair.scoresA).not.toBe(pair.scoresB);
	expect(pair.testFraction).toBe(1 / nested.folds.length);
	expect(pair.partitionKey).toBe(nested.partitionKey);
});

test('rejects different keys, different scoring, and a single fold', () => {
	const keyError = new TrainingError(
		'invalid-request',
		'pairedPartitionScores requires results from the same partition plan.'
	);
	expect(() => pairedPartitionScores(a, { ...b, partitionKey: 'different' })).toThrow(keyError);
	expect(() => pairedPartitionScores(a, nested)).toThrow(keyError);
	expect(() => pairedPartitionScores(a, { ...b, scoring: 'f1' })).toThrow(
		new TrainingError('invalid-request', 'pairedPartitionScores requires equal scoring.')
	);
	expect(() => pairedPartitionScores(a, { ...b, folds: b.folds.slice(0, 1) })).toThrow(
		new TrainingError('invalid-request', 'pairedPartitionScores requires at least two folds.')
	);
});
