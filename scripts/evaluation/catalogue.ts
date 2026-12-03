import inventory from '../../specification/public-api/model-specifications/index.json';
import type { Comparability, TaskType } from './manifest';

export interface CatalogueEntry {
	id: string;
	task: TaskType | 'pipeline';
	backend: 'wasm' | 'typescript' | 'mixed';
	comparability: Comparability;
	exclusions: string[];
	datasets: string[];
}
const entry = (
	id: string,
	task: CatalogueEntry['task'],
	backend: CatalogueEntry['backend'],
	datasets: string[],
	exclusions: string[] = []
): CatalogueEntry => ({
	id,
	task,
	backend,
	comparability: exclusions.length ? 'matched-with-documented-exclusions' : 'matched',
	exclusions,
	datasets
});
export const catalogue: CatalogueEntry[] = [
	entry('linear-regression', 'regression', 'wasm', [
		'synthetic-linear-v1',
		'synthetic-collinear-scaled-v1',
		'diabetes'
	]),
	entry('polynomial-regression', 'regression', 'wasm', ['synthetic-nonlinear-v1', 'diabetes']),
	entry(
		'logistic-regression',
		'classification',
		'wasm',
		[
			'synthetic-binary-overlap-v1',
			'synthetic-multiclass-3-v1',
			'synthetic-imbalanced-v1',
			'synthetic-subgroup-v1',
			'iris',
			'breast-cancer'
		],
		['Weighted per-head mapping is not established.']
	),
	entry('bernoulli-nb', 'classification', 'typescript', ['synthetic-counts-v1']),
	entry(
		'multinomial-nb',
		'classification',
		'typescript',
		['synthetic-counts-v1'],
		['Negative features are unsupported.']
	),
	entry(
		'gaussian-nb',
		'classification',
		'typescript',
		['synthetic-binary-overlap-v1', 'synthetic-multiclass-3-v1', 'iris', 'wine'],
		['Variance floors differ near zero.']
	),
	entry('k-neighbors-classifier', 'classification', 'typescript', [
		'synthetic-binary-overlap-v1',
		'synthetic-multiclass-3-v1',
		'iris',
		'wine'
	]),
	entry('k-neighbors-regressor', 'regression', 'typescript', [
		'synthetic-nonlinear-v1',
		'diabetes'
	]),
	entry('decision-tree-classifier', 'classification', 'typescript', [
		'synthetic-binary-overlap-v1',
		'synthetic-multiclass-3-v1',
		'synthetic-subgroup-v1',
		'iris',
		'breast-cancer'
	]),
	entry(
		'decision-tree-regressor',
		'regression',
		'typescript',
		['synthetic-nonlinear-v1', 'diabetes'],
		['friedman_mse is not comparable to scikit-learn.']
	),
	entry(
		'mlp-classifier',
		'classification',
		'typescript',
		['synthetic-binary-separable-v1', 'synthetic-multiclass-3-v1', 'iris'],
		['Different initialisation; compare quality, not weights.']
	),
	entry(
		'mlp-regressor',
		'regression',
		'typescript',
		['synthetic-linear-v1', 'synthetic-nonlinear-v1', 'diabetes'],
		['Different MSE gradient and initialisation; compare quality, not weights.']
	),
	entry('support-vector-classifier', 'classification', 'wasm', [
		'synthetic-binary-overlap-v1',
		'synthetic-imbalanced-v1',
		'iris',
		'breast-cancer'
	]),
	entry('support-vector-regressor', 'regression', 'wasm', ['synthetic-nonlinear-v1', 'diabetes']),
	entry(
		'k-means',
		'clustering',
		'typescript',
		['synthetic-clusters-3-v1', 'iris'],
		['Different k-means++ random streams.']
	),
	entry(
		'pca',
		'dimensionality-reduction',
		'typescript',
		['synthetic-clusters-3-v1', 'iris', 'wine'],
		['scale=true uses sample standard deviation.']
	),
	entry('pca-pipeline', 'pipeline', 'mixed', [], ['MultinomialNB is incompatible.'])
];
export function assertCompleteCatalogueCoverage(
	entries: readonly CatalogueEntry[] = catalogue,
	ids: readonly string[] = inventory.models.map((x) => x.id)
): void {
	const actual = entries.filter((x) => x.id !== 'pca-pipeline').map((x) => x.id);
	if (
		new Set(actual).size !== actual.length ||
		actual.length !== ids.length ||
		actual.some((x) => !ids.includes(x)) ||
		ids.some((x) => !actual.includes(x)) ||
		entries.filter((x) => x.id === 'pca-pipeline').length !== 1
	)
		throw new Error('Catalogue does not match the implemented model inventory');
}
export function ridgeAlpha(alphaWeb: number, nTrain: number): number {
	return (nTrain * alphaWeb) / 2;
}
export function logisticC(cSklearn: number, nTrain: number): number {
	return nTrain * cSklearn;
}
/** Resolve the recorded estimator seed without adding unsupported web tree options. */
export function seededQualityOptions(id: string, nTrain: number, seed: number) {
	const options = qualityOptions(id, nTrain);
	if (['mlp-classifier', 'mlp-regressor', 'k-means'].includes(id)) options.web.randomState = seed;
	if (
		[
			'mlp-classifier',
			'mlp-regressor',
			'k-means',
			'decision-tree-classifier',
			'decision-tree-regressor'
		].includes(id)
	)
		options.sklearn.random_state = seed;
	return options;
}
/** The fixed, pre-fit quality-v1 configuration and its documented reference mapping. */
export function qualityOptions(
	id: string,
	nTrain: number
): { web: Record<string, unknown>; estimator: string; sklearn: Record<string, unknown> } {
	if (!Number.isSafeInteger(nTrain) || nTrain < 1) throw new Error('Invalid training count');
	switch (id) {
		case 'linear-regression':
			return {
				web: { solver: 'ols', alpha: 0, fitIntercept: true },
				estimator: 'LinearRegression',
				sklearn: { fit_intercept: true }
			};
		case 'polynomial-regression':
			return {
				web: { degree: 2, fitIntercept: true },
				estimator: 'PolynomialFeatures+LinearRegression',
				sklearn: { degree: 2, include_bias: false, fit_intercept: true }
			};
		case 'logistic-regression':
			return {
				web: {
					solver: 'lbfgs',
					penalty: 'l2',
					C: logisticC(1, nTrain),
					fitIntercept: true,
					maxIter: 500,
					tol: 1e-8
				},
				estimator: 'LogisticRegression/OvR',
				sklearn: { solver: 'lbfgs', C: 1, fit_intercept: true, max_iter: 500, tol: 1e-8 }
			};
		case 'bernoulli-nb':
			return {
				web: { alpha: 1, binarize: 0, fitPrior: true },
				estimator: 'BernoulliNB',
				sklearn: { alpha: 1, binarize: 0, fit_prior: true }
			};
		case 'multinomial-nb':
			return {
				web: { alpha: 1, fitPrior: true },
				estimator: 'MultinomialNB',
				sklearn: { alpha: 1, fit_prior: true }
			};
		case 'gaussian-nb':
			return {
				web: { varSmoothing: 1e-9 },
				estimator: 'GaussianNB',
				sklearn: { var_smoothing: 1e-9 }
			};
		case 'k-neighbors-classifier':
		case 'k-neighbors-regressor':
			return {
				web: { nNeighbors: 5, weights: 'uniform', metric: 'euclidean' },
				estimator:
					id === 'k-neighbors-classifier'
						? 'KNeighborsClassifier'
						: 'KNeighborsRegressor',
				sklearn: {
					n_neighbors: 5,
					weights: 'uniform',
					metric: 'euclidean',
					algorithm: 'brute'
				}
			};
		case 'decision-tree-classifier':
		case 'decision-tree-regressor': {
			const criterion = id.endsWith('classifier') ? 'gini' : 'squared_error';
			return {
				web: { maxDepth: 5, minSamplesSplit: 2, minSamplesLeaf: 1, criterion },
				estimator: id.endsWith('classifier')
					? 'DecisionTreeClassifier'
					: 'DecisionTreeRegressor',
				sklearn: {
					max_depth: 5,
					min_samples_split: 2,
					min_samples_leaf: 1,
					criterion,
					max_features: null
				}
			};
		}
		case 'mlp-classifier':
		case 'mlp-regressor':
			return {
				web: {
					hiddenLayerSizes: [16],
					activation: 'tanh',
					solver: 'sgd',
					learningRate: 0.01,
					maxIter: 300,
					tol: 0,
					validationFraction: null
				},
				estimator: id.endsWith('classifier') ? 'MLPClassifier' : 'MLPRegressor',
				sklearn: {
					hidden_layer_sizes: [16],
					activation: 'tanh',
					solver: 'sgd',
					learning_rate_init: 0.01,
					max_iter: 300,
					tol: 0,
					alpha: 0,
					momentum: 0,
					nesterovs_momentum: false,
					shuffle: false,
					early_stopping: false,
					batch_size: nTrain
				}
			};
		case 'support-vector-classifier':
		case 'support-vector-regressor':
			return {
				web: {
					kernel: 'rbf',
					C: 1,
					gamma: 'scale',
					tol: 1e-3,
					...(id.endsWith('classifier') ? { probability: false } : { epsilon: 0.1 })
				},
				estimator: id.endsWith('classifier') ? 'SVC' : 'SVR',
				sklearn: {
					kernel: 'rbf',
					C: 1,
					gamma: 'scale',
					tol: 1e-3,
					...(id.endsWith('classifier') ? { probability: false } : { epsilon: 0.1 })
				}
			};
		case 'k-means':
			return {
				web: { nClusters: 3, maxIterations: 100, tolerance: 1e-6 },
				estimator: 'KMeans',
				sklearn: {
					n_clusters: 3,
					max_iter: 100,
					tol: 1e-6,
					n_init: 1,
					init: 'k-means++',
					algorithm: 'lloyd'
				}
			};
		case 'pca':
			return {
				web: { nComponents: 2, center: true, scale: false },
				estimator: 'PCA',
				sklearn: { n_components: 2, svd_solver: 'full', whiten: false }
			};
		default:
			throw new Error(`No quality-v1 configuration for ${id}`);
	}
}
export function comparabilityForOptions(
	model: string,
	options: Record<string, unknown>
): { comparability: Comparability; reason: string | null } {
	if (model === 'decision-tree-regressor' && options.criterion === 'friedman_mse')
		return { comparability: 'not-comparable', reason: 'friedman_mse uses plain MSE in web-ml' };
	const e = catalogue.find((x) => x.id === model);
	if (!e) throw new Error(`Unknown model: ${model}`);
	return { comparability: e.comparability, reason: e.exclusions.join('; ') || null };
}
