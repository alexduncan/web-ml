import { describe, expect, test } from 'bun:test';
import { workerProfileForAlgorithm } from './worker-profiles';
import { backendIdentityForAlgorithm, MODEL_WASM_MODULES } from './model-backends';

describe('workerProfileForAlgorithm', () => {
	test('groups public algorithms by their shared worker kernels', () => {
		expect(workerProfileForAlgorithm('linear-regression')).toBe('linear');
		expect(workerProfileForAlgorithm('polynomial-regression')).toBe('linear');
		expect(workerProfileForAlgorithm('logistic-regression')).toBe('logistic');
		expect(workerProfileForAlgorithm('mlp-classifier')).toBe('mlp');
		expect(workerProfileForAlgorithm('mlp-regressor')).toBe('mlp');
		expect(workerProfileForAlgorithm('k-means')).toBe('clustering');
		expect(workerProfileForAlgorithm('pca')).toBe('pca');
		expect(workerProfileForAlgorithm('decision-tree-classifier')).toBe('tree');
		expect(workerProfileForAlgorithm('decision-tree-regressor')).toBe('tree');
		expect(workerProfileForAlgorithm('k-neighbors-classifier')).toBe('neighbors');
		expect(workerProfileForAlgorithm('k-neighbors-regressor')).toBe('neighbors');
		expect(workerProfileForAlgorithm('gaussian-nb')).toBe('naive-bayes');
		expect(workerProfileForAlgorithm('multinomial-nb')).toBe('naive-bayes');
		expect(workerProfileForAlgorithm('bernoulli-nb')).toBe('naive-bayes');
		expect(workerProfileForAlgorithm('support-vector-classifier')).toBe('svm');
		expect(workerProfileForAlgorithm('support-vector-regressor')).toBe('svm');
	});

	test('maps models to versioned WASM artifacts and pool identities', () => {
		expect(MODEL_WASM_MODULES['linear-regression']?.artifact).toBe('linear-regression.v2.wasm');
		expect(backendIdentityForAlgorithm('linear-regression')).toBe('linear-regression-wasm@2');
		expect(backendIdentityForAlgorithm('polynomial-regression')).toBe(
			'linear-regression-wasm@2'
		);
		expect(MODEL_WASM_MODULES['logistic-regression']?.artifact).toBe(
			'logistic-regression.v1.wasm'
		);
		expect(backendIdentityForAlgorithm('logistic-regression')).toBe(
			'logistic-regression-wasm@1'
		);
	});
});
