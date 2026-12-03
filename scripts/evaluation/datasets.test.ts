import { describe, expect, test } from 'bun:test';
import {
	applyStandardScaler,
	buildScalingDataset,
	buildSynthetic,
	canonicalDataset,
	fitStandardScaler,
	makeFolds,
	syntheticIds
} from './datasets';
import { canonicalJson, validateDataset } from './manifest';
describe('evaluation datasets', () => {
	test('materialises deterministic synthetic and canonical data', () => {
		for (const id of syntheticIds) {
			const d = buildSynthetic(id, 17);
			validateDataset(d);
			expect(canonicalJson(d)).toBe(canonicalJson(buildSynthetic(id, 17)));
		}
		for (const id of ['iris', 'diabetes'] as const) validateDataset(canonicalDataset(id));
		validateDataset(buildScalingDataset(100, 3, 'classification', 17));
	});
	test('splits deterministically and scales strictly on training rows', () => {
		const d = buildSynthetic('synthetic-binary-overlap-v1', 17);
		const folds = makeFolds(d.n_samples, 3, [17, 29], d.y!);
		expect(folds).toEqual(makeFolds(d.n_samples, 3, [17, 29], d.y!));
		expect(makeFolds(150, 3, [17])).toEqual(makeFolds(150, 3, [17]));
		const fold = folds[0]!;
		const first = fitStandardScaler(d.x, d.n_features, fold.train_indices);
		const perturbed = Float64Array.from(d.x);
		for (const i of fold.test_indices)
			for (let j = 0; j < d.n_features; j++) perturbed[i * d.n_features + j] = 100000;
		const second = fitStandardScaler(perturbed, d.n_features, fold.train_indices);
		expect(first).toEqual(second);
		expect(applyStandardScaler(d.x, d.n_features, fold.test_indices, first).length).toBe(
			fold.test_indices.length * d.n_features
		);
	});
});
