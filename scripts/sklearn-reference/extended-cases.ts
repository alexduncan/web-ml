export type ReferenceKind =
	'ols' | 'ridge' | 'polynomial' | 'classifier' | 'regressor' | 'kmeans' | 'pca';
export interface ExtendedCase {
	model_id: string;
	case_id: string;
	reference_kind: Exclude<ReferenceKind, 'ols' | 'classifier'>;
	x_train: number[][];
	y_train: number[] | null;
	x_predict: number[][];
	worker_options: Record<string, unknown>;
	reference_options: Record<string, unknown>;
	atol: number;
	rtol: number;
	output_shapes: Record<string, number[]>;
	mapping: { id: string; specification_refs: string[]; derivation: string };
	tree_inspection?: boolean;
}
const linear = [
	[0, 4],
	[1, 2],
	[3, 2],
	[4, 4]
];
const neighbours = [[0], [1], [2], [3], [4], [5]];
const regression = [[-2], [-1.5], [-1], [-0.5], [0], [0.5], [1], [1.5], [2]];
const clusters = [
	[-10, -10],
	[-10, -8],
	[-8, -10],
	[-8, -8],
	[0, 10],
	[0, 12],
	[2, 10],
	[2, 12],
	[10, -10],
	[10, -8],
	[12, -10],
	[12, -8]
];
const pca = [
	[5, 2, 3],
	[-3, 2, 3],
	[1, 4, 3],
	[1, 0, 3],
	[1, 2, 4],
	[1, 2, 2]
];
const mapping = (id: string, derivation: string) => ({
	id,
	derivation,
	specification_refs: ['specification/plans/rigorous-model-evaluation.md']
});
export const extendedCases: readonly ExtendedCase[] = [
	{
		model_id: 'linear-regression',
		case_id: 'ridge-l2-intercept',
		reference_kind: 'ridge',
		x_train: linear,
		y_train: [-3, 4, 10, 9],
		x_predict: [
			[0, 3],
			[2, 2],
			[4, 5]
		],
		worker_options: { penalty: 'l2', alpha: 1, solver: 'ols', fitIntercept: true },
		reference_options: { alpha: 2, fit_intercept: true, solver: 'svd' },
		atol: 1e-8,
		rtol: 1e-8,
		output_shapes: { coefficients: [2], predictions: [3], residuals: [4] },
		mapping: mapping(
			'ridge-v1',
			'Ridge alpha = n*alpha_web/2; coefficients [2.5,-4/3], intercept 4.'
		)
	},
	{
		model_id: 'polynomial-regression',
		case_id: 'degree-2-ols',
		reference_kind: 'polynomial',
		x_train: regression,
		y_train: regression.map(([x]) => 1 + 2 * x! + x! ** 2),
		x_predict: [[-1.75], [0.25], [1.75]],
		worker_options: {
			degree: 2,
			interactionOnly: false,
			includeBias: false,
			fitIntercept: true,
			solver: 'ols',
			penalty: 'none'
		},
		reference_options: { degree: 2, include_bias: false, fit_intercept: true },
		atol: 1e-8,
		rtol: 1e-8,
		output_shapes: { predictions: [3], residuals: [9] },
		mapping: mapping(
			'polynomial-v1',
			'Positive powers in ascending order, no bias feature; separate intercept.'
		)
	},
	...(['uniform', 'distance'] as const).map((weight): ExtendedCase => ({
		model_id: 'k-neighbors-regressor',
		case_id: weight === 'uniform' ? 'uniform-neighbors' : 'distance-exact-match',
		reference_kind: 'regressor',
		x_train: neighbours,
		y_train: [0, 1, 4, 9, 16, 25],
		x_predict: [[1], [2.25], [3.75]],
		worker_options: { nNeighbors: 3, weights: weight, metric: 'euclidean' },
		reference_options: {
			n_neighbors: 3,
			weights: weight,
			metric: 'euclidean',
			algorithm: 'brute'
		},
		atol: 1e-9,
		rtol: 1e-9,
		output_shapes: { predictions: [3] },
		mapping: mapping(
			'knn-regression-v1',
			'Euclidean neighbours and identical exact-match voting.'
		)
	})),
	{
		model_id: 'decision-tree-regressor',
		case_id: 'unique-split-mse',
		reference_kind: 'regressor',
		x_train: neighbours,
		y_train: [0, 0, 0, 5, 5, 12],
		x_predict: [[0.5], [2.5], [4.5]],
		worker_options: {
			criterion: 'squared_error',
			maxDepth: 2,
			minSamplesSplit: 2,
			minSamplesLeaf: 1
		},
		reference_options: {
			criterion: 'squared_error',
			max_depth: 2,
			min_samples_split: 2,
			min_samples_leaf: 1
		},
		atol: 1e-9,
		rtol: 1e-9,
		output_shapes: { predictions: [3] },
		mapping: mapping('tree-mse-v1', 'Unique squared-error splits.')
	},
	...[
		{
			name: 'path',
			worker: { ccpAlpha: 0 },
			reference: { ccp_alpha: 0 },
			inspection: true,
			id: 'tree-ccp-v1'
		},
		{
			name: 'alpha-low',
			worker: { ccpAlpha: 2 },
			reference: { ccp_alpha: 2 },
			inspection: true,
			id: 'tree-ccp-v1'
		},
		{
			name: 'alpha-high',
			worker: { ccpAlpha: 9 },
			reference: { ccp_alpha: 9 },
			inspection: true,
			id: 'tree-ccp-v1'
		},
		{
			name: 'leaf-budget',
			worker: { maxLeafNodes: 2 },
			reference: { max_leaf_nodes: 2 },
			inspection: false,
			id: 'tree-leaf-budget-v1'
		},
		{
			name: 'fractions',
			worker: { minSamplesSplit: 0.4, minSamplesLeaf: 0.2 },
			reference: { min_samples_split: 0.4, min_samples_leaf: 0.2 },
			inspection: false,
			id: 'tree-fractional-minimum-v1'
		}
	].map((variant): ExtendedCase => ({
		model_id: 'decision-tree-regressor',
		case_id: `tree-${variant.name}`,
		reference_kind: 'regressor',
		x_train: neighbours,
		y_train: [0, 0, 0, 5, 5, 12],
		x_predict: [[0.5], [3.5], [5]],
		worker_options: { criterion: 'squared_error', ...variant.worker },
		reference_options: { criterion: 'squared_error', random_state: 7, ...variant.reference },
		atol: 1e-9,
		rtol: 1e-9,
		output_shapes: { predictions: [3] },
		tree_inspection: variant.inspection,
		mapping: mapping(variant.id, 'One-feature gain-separated tree with deterministic pruning.')
	})),
	{
		model_id: 'mlp-regressor',
		case_id: 'seeded-full-batch-sgd',
		reference_kind: 'regressor',
		x_train: regression,
		y_train: regression.map(([x]) => 0.5 * x! + 0.1 * x! ** 2),
		x_predict: [[-1.75], [-0.75], [0.25], [1.25], [1.75]],
		worker_options: {
			hiddenLayerSizes: [6],
			activation: 'tanh',
			solver: 'sgd',
			learningRate: 0.05,
			maxIter: 250,
			tol: 0,
			validationFraction: null,
			randomState: 7
		},
		reference_options: {
			hidden_layer_sizes: [6],
			activation: 'tanh',
			solver: 'sgd',
			learning_rate: 'constant',
			learning_rate_init: 0.05,
			batch_size: 9,
			max_iter: 250,
			tol: 0,
			n_iter_no_change: 250,
			shuffle: false,
			momentum: 0,
			alpha: 0,
			nesterovs_momentum: false,
			early_stopping: false,
			random_state: 7
		},
		atol: 0,
		rtol: 0,
		output_shapes: { predictions: [5, 1] },
		mapping: mapping(
			'mlp-quality-v1',
			'Distinct RNG and gradient scale; both held-out R² >= 0.85, no weight comparison.'
		)
	},
	...(['linear', 'rbf'] as const).map((kernel): ExtendedCase => ({
		model_id: 'support-vector-regressor',
		case_id: `${kernel}-svr`,
		reference_kind: 'regressor',
		x_train: regression,
		y_train: regression.map(([x]) => x! * 0.5),
		x_predict: [[-1.75], [-0.25], [1.25]],
		worker_options:
			kernel === 'linear'
				? { kernel, C: 1, epsilon: 0.1, tol: 1e-6 }
				: { kernel, C: 10, gamma: 0.5, epsilon: 0.05, tol: 1e-8 },
		reference_options:
			kernel === 'linear'
				? { kernel, C: 1, epsilon: 0.1, tol: 1e-6 }
				: { kernel, C: 10, gamma: 0.5, epsilon: 0.05, tol: 1e-8 },
		atol: 1e-5,
		rtol: 1e-5,
		output_shapes: { predictions: [3] },
		mapping: mapping('libsvm-svr-v1', 'Shared LIBSVM epsilon-SVR parameters.')
	})),
	{
		model_id: 'k-means',
		case_id: 'well-separated-3-clusters',
		reference_kind: 'kmeans',
		x_train: clusters,
		y_train: null,
		x_predict: [
			[-9, -9],
			[1, 11],
			[11, -9]
		],
		worker_options: { nClusters: 3, maxIterations: 100, tolerance: 1e-6, randomState: 7 },
		reference_options: {
			n_clusters: 3,
			init: 'k-means++',
			n_init: 1,
			algorithm: 'lloyd',
			max_iter: 100,
			tol: 1e-6,
			random_state: 7
		},
		atol: 1e-6,
		rtol: 1e-6,
		output_shapes: { predictions: [3], labels: [12] },
		mapping: mapping(
			'kmeans-partition-v1',
			'Three squares with centres (-9,-9), (1,11), (11,-9); inertia 24.'
		)
	},
	{
		model_id: 'pca',
		case_id: 'distinct-eigenvalues-centered',
		reference_kind: 'pca',
		x_train: pca,
		y_train: null,
		x_predict: [
			[3, 3, 4],
			[0, 1, 2]
		],
		worker_options: { nComponents: 2, center: true, scale: false },
		reference_options: { n_components: 2, svd_solver: 'full', whiten: false },
		atol: 1e-8,
		rtol: 1e-8,
		output_shapes: { explained_variance: [2], projector: [3, 3], reconstruction: [2, 3] },
		mapping: mapping(
			'pca-centred-v1',
			'Covariance eigenvalues [32/5,8/5,2/5]; projector = components transpose times components.'
		)
	}
];
