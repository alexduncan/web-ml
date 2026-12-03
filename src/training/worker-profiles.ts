import type { TrainingRequest } from './types';
import type { WorkerProfile } from './worker-protocol';

/**
 * Select the smallest compute-worker bundle that implements an algorithm.
 *
 * @param algorithm - Public training algorithm discriminator.
 * @returns The grouped worker profile loaded by the orchestrator.
 * @throws {Error} If the training request contains an unknown algorithm.
 * @example
 * ```ts
 * const profile = workerProfileForAlgorithm('linear-regression');
 * ```
 */
export function workerProfileForAlgorithm(algorithm: TrainingRequest['algorithm']): WorkerProfile {
	switch (algorithm) {
		case 'linear-regression':
		case 'polynomial-regression':
			return 'linear';
		case 'logistic-regression':
			return 'logistic';
		case 'mlp-regressor':
		case 'mlp-classifier':
			return 'mlp';
		case 'k-means':
			return 'clustering';
		case 'pca':
			return 'pca';
		case 'pca-pipeline':
			throw new Error('PCA pipelines use sequential PCA and estimator worker profiles.');
		case 'decision-tree-classifier':
		case 'decision-tree-regressor':
			return 'tree';
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
			return 'neighbors';
		case 'gaussian-nb':
		case 'multinomial-nb':
		case 'bernoulli-nb':
			return 'naive-bayes';
		case 'support-vector-classifier':
		case 'support-vector-regressor':
			return 'svm';
		case 'hyperparameter-tuning':
			throw new Error(
				'Tuning requests run in the orchestrator and do not use a single worker profile.'
			);
	}
}
