import { describe, expect, test } from 'bun:test';
import { readdir, readFile } from 'node:fs/promises';
import { INPUT_SCALE_SENSITIVITY, resolveInputScaleSensitivity } from './input-scale-sensitivity';
import type { BaseTrainingAlgorithm } from './types';

test('catalogue projections match all model entries and their rule option names', async () => {
	const dir = 'specification/public-api/model-specifications/models';
	const files = (await readdir(dir)).filter((name) => name.endsWith('.json'));
	const ids: string[] = [];
	for (const file of files) {
		const doc: {
			id: BaseTrainingAlgorithm;
			inputScaleSensitivity: unknown;
			hyperparameters: { name: string }[];
		} = JSON.parse(await readFile(`${dir}/${file}`, 'utf8'));
		ids.push(doc.id);
		expect(doc.inputScaleSensitivity).toEqual(INPUT_SCALE_SENSITIVITY[doc.id]);
		const entry: {
			readonly when?: readonly {
				readonly when: Readonly<Record<string, string | boolean>>;
			}[];
		} = INPUT_SCALE_SENSITIVITY[doc.id];
		for (const rule of entry.when ?? [])
			for (const key of Object.keys(rule.when))
				expect(doc.hyperparameters.some((option) => option.name === key)).toBe(true);
	}
	expect(Object.keys(INPUT_SCALE_SENSITIVITY).sort()).toEqual([...ids, 'pca-pipeline'].sort());
});

describe('resolveInputScaleSensitivity', () => {
	test('uses effective solver, penalty and PCA defaults', () => {
		for (const algorithm of ['linear-regression', 'polynomial-regression'] as const) {
			for (const options of [{}, { solver: 'ols', penalty: 'none' }])
				expect(resolveInputScaleSensitivity({ algorithm, options })).toBe('invariant');
			for (const options of [{ penalty: 'l2' }, { solver: 'sgd' }, { solver: 'adam' }])
				expect(resolveInputScaleSensitivity({ algorithm, options })).toBe('sensitive');
		}
		for (const options of [{}, { penalty: 'none' }, { solver: 'lbfgs' }, { penalty: 'l2' }])
			expect(
				resolveInputScaleSensitivity({ algorithm: 'logistic-regression', options })
			).toBe('sensitive');
		for (const options of [{}, { scale: false }])
			expect(resolveInputScaleSensitivity({ algorithm: 'pca', options })).toBe('sensitive');
		expect(resolveInputScaleSensitivity({ algorithm: 'pca', options: { scale: true } })).toBe(
			'invariant'
		);
		expect(
			resolveInputScaleSensitivity({ algorithm: 'pca-pipeline', pcaOptions: { scale: true } })
		).toBe('invariant');
		expect(
			resolveInputScaleSensitivity({
				algorithm: 'pca-pipeline',
				pcaOptions: { scale: true },
				estimator: { algorithm: 'decision-tree-classifier' }
			})
		).toBe('invariant');
		expect(resolveInputScaleSensitivity({ algorithm: 'pca-pipeline' })).toBe('sensitive');
	});
	test('classifies the remaining model families', () => {
		for (const algorithm of [
			'k-neighbors-classifier',
			'k-neighbors-regressor',
			'support-vector-classifier',
			'support-vector-regressor',
			'mlp-classifier',
			'mlp-regressor',
			'k-means'
		] as const)
			expect(resolveInputScaleSensitivity({ algorithm })).toBe('sensitive');
		for (const algorithm of [
			'decision-tree-classifier',
			'decision-tree-regressor',
			'gaussian-nb'
		] as const)
			expect(resolveInputScaleSensitivity({ algorithm })).toBe('invariant');
		for (const algorithm of ['multinomial-nb', 'bernoulli-nb'] as const)
			expect(resolveInputScaleSensitivity({ algorithm })).toBe('not-applicable');
	});
});
