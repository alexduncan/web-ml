import type { TrainingRequest } from '../../src/training/types';
import type { DecisionTreeClassifierOptions } from '../../src/models/trees/types';
import catalogue from '../../specification/public-api/model-specifications/index.json';

type ClassifierRequest = Extract<
	TrainingRequest,
	{ algorithm: 'logistic-regression' } | { classLabels: readonly unknown[] }
>;
export type ClassifierId = ClassifierRequest['algorithm'];
type WorkerOptions = {
	[Id in ClassifierId]: Pick<
		Extract<ClassifierRequest, { algorithm: Id }>,
		'algorithm' | 'options'
	>;
}[ClassifierId];

interface ClassifierCase {
	readonly caseId: string;
	readonly worker: WorkerOptions;
	readonly referenceOptions: Readonly<
		Record<
			string,
			string | boolean | number | readonly number[] | Readonly<Record<string, number>>
		>
	>;
	readonly treeInspection?: boolean;
	readonly expandedOnly?: boolean;
	readonly xTrain: number[][];
	readonly yTrain: string[];
	readonly xPredict: number[][];
	/** Null selects exact labels alone. Otherwise this is both absolute and relative probability tolerance. */
	readonly probabilityTolerance: number | null;
	/** Compare independent binary heads and encode worker targets in this order. */
	readonly ovrHeadOrder?: readonly string[];
	readonly margin?: { readonly positiveLabel: string; readonly tolerance: number };
	/**
	 * Also compare fitted coefficients and intercepts. `centreCoefficients` applies the canonical
	 * class-centring to the reference columns; `zeroPatternThreshold` additionally checks which
	 * coefficients are exactly zero.
	 */
	readonly parameters?: {
		readonly tolerance: number;
		readonly centreCoefficients: boolean;
		readonly zeroPatternThreshold?: number;
	};
}

const counts = {
	xTrain: [
		[5, 1, 0],
		[3, 0, 2],
		[6, 1, 2],
		[2, 0, 0],
		[0, 5, 2],
		[1, 4, 0],
		[2, 6, 1],
		[1, 0, 5],
		[0, 2, 4]
	],
	yTrain: ['red', 'red', 'red', 'red', 'green', 'green', 'green', 'blue', 'blue'],
	xPredict: [
		[4, 1, 1],
		[0, 3, 1],
		[1, 1, 3],
		[3, 2, 0]
	]
};

const overlapping = {
	xTrain: [[-4], [-3], [-2], [-1], [0], [1], [2], [3], [4], [5]],
	yTrain: ['low', 'low', 'low', 'high', 'low', 'low', 'high', 'high', 'high', 'high'],
	xPredict: [[-2.7], [-0.6], [1.7], [3.8]]
};

const separable = {
	xTrain: [[-4], [-3], [-2], [-1], [1], [2], [3], [4]],
	yTrain: ['left', 'left', 'left', 'left', 'right', 'right', 'right', 'right'],
	xPredict: [[-3.5], [-1.5], [1.5], [3.5]]
};

const duplicateVotes = {
	xTrain: [[0], [0], [0], [0.1], [0.2], [4], [4.1], [4.2], [4.3], [4.4]],
	yTrain: ['A', 'A', 'B', 'B', 'B', 'A', 'A', 'A', 'A', 'A'],
	xPredict: [[0], [0.16], [4.12]]
};

const sharedPoints = [
	[0, 0],
	[0.5, 0],
	[0, 0.5]
];
const ovrGroups = [
	{ label: 'red', rows: [...sharedPoints, [-2, -1], [-2, 0], [-1, -1], [-1, 0]] },
	{ label: 'blue', rows: [...sharedPoints, [1, -1], [2, -1], [2, 0]] },
	{ label: 'green', rows: [...sharedPoints, [0, 2], [-1, 2]] }
];

const overlapPoints = [
	[0, 0],
	[1, 0],
	[0, 1],
	[1, 1]
];
const multinomialGroups = [
	{
		label: 'red',
		rows: [
			...overlapPoints,
			[2, 0.2],
			[2.4, -0.1],
			[1.8, 0.5],
			[2.2, 0.4],
			[2.6, 0.1],
			[1.9, -0.3]
		]
	},
	{ label: 'green', rows: [...overlapPoints, [0.1, 2], [-0.2, 2.3], [0.4, 1.8], [0.2, 2.5]] },
	{ label: 'blue', rows: [...overlapPoints, [-1, -1.2], [-1.3, -0.8]] }
];
const multinomialFixture = {
	xTrain: multinomialGroups.flatMap((group) => group.rows),
	yTrain: multinomialGroups.flatMap((group) => group.rows.map(() => group.label)),
	xPredict: [
		[2, 0],
		[0, 2],
		[-1, -1],
		[0.5, 0.5],
		[1.5, 1.5]
	]
};

const unpenalisedLogistic = {
	worker: {
		algorithm: 'logistic-regression',
		options: { solver: 'lbfgs', penalty: 'none', fitIntercept: true, tol: 1e-10, maxIter: 300 }
	},
	referenceOptions: { solver: 'lbfgs', C: 'inf', fit_intercept: true, tol: 1e-10, max_iter: 300 },
	probabilityTolerance: 1e-5
} as const;

export const classifierCases: readonly ClassifierCase[] = [
	{
		...counts,
		caseId: 'thresholded-events',
		worker: { algorithm: 'bernoulli-nb', options: { alpha: 0.5, binarize: 1, fitPrior: true } },
		referenceOptions: { alpha: 0.5, binarize: 1, fit_prior: true },
		probabilityTolerance: 1e-9
	},
	{
		...counts,
		caseId: 'token-counts',
		worker: { algorithm: 'multinomial-nb', options: { alpha: 0.5, fitPrior: true } },
		referenceOptions: { alpha: 0.5, fit_prior: true },
		probabilityTolerance: 1e-9
	},
	{
		caseId: 'overlapping-gaussians',
		xTrain: [[-3], [-2], [-1], [0], [1], [2], [3], [4], [5]],
		yTrain: ['cold', 'cold', 'cold', 'mild', 'mild', 'mild', 'warm', 'warm', 'warm'],
		xPredict: [[-1.5], [0.6], [1.9], [3.6]],
		worker: { algorithm: 'gaussian-nb', options: { varSmoothing: 0.01 } },
		referenceOptions: { var_smoothing: 0.01 },
		probabilityTolerance: 1e-9
	},
	{
		...overlapping,
		caseId: 'three-neighbor-votes',
		worker: {
			algorithm: 'k-neighbors-classifier',
			options: { nNeighbors: 3, weights: 'uniform', metric: 'euclidean', algorithm: 'brute' }
		},
		referenceOptions: {
			n_neighbors: 3,
			weights: 'uniform',
			metric: 'euclidean',
			algorithm: 'brute'
		},
		probabilityTolerance: 1e-9
	},
	...(['uniform', 'distance'] as const).map((weights) => ({
		...duplicateVotes,
		caseId: `duplicate-votes-${weights}`,
		worker: {
			algorithm: 'k-neighbors-classifier',
			options: { nNeighbors: 5, weights, metric: 'euclidean', algorithm: 'brute' }
		} as const,
		referenceOptions: { n_neighbors: 5, weights, metric: 'euclidean', algorithm: 'brute' },
		probabilityTolerance: 1e-9
	})),
	{
		...overlapping,
		caseId: 'one-feature-stump',
		worker: {
			algorithm: 'decision-tree-classifier',
			options: { criterion: 'gini', maxDepth: 1 }
		},
		referenceOptions: { criterion: 'gini', max_depth: 1, random_state: 7 },
		probabilityTolerance: 1e-9
	},
	...(['gini', 'entropy'] as const).flatMap((criterion) => {
		const fixture = {
			xTrain: [[0], [1], [2], [3], [4], [5], [6], [7]],
			yTrain: ['A', 'A', 'B', 'B', 'C', 'C', 'C', 'C'],
			xPredict: [[0.5], [2.5], [5.5]]
		};
		const variants: Array<{
			name: string;
			worker: DecisionTreeClassifierOptions;
			reference: Record<string, string | number | Record<string, number>>;
			inspection: boolean;
		}> = [
			{
				name: 'path',
				worker: { ccpAlpha: 0 },
				reference: { ccp_alpha: 0 },
				inspection: true
			},
			{
				name: 'alpha-low',
				worker: { ccpAlpha: criterion === 'gini' ? 0.1 : 0.25 },
				reference: { ccp_alpha: criterion === 'gini' ? 0.1 : 0.25 },
				inspection: true
			},
			{
				name: 'alpha-high',
				worker: { ccpAlpha: criterion === 'gini' ? 0.3 : 0.75 },
				reference: { ccp_alpha: criterion === 'gini' ? 0.3 : 0.75 },
				inspection: true
			},
			{
				name: 'leaf-budget',
				worker: { maxLeafNodes: 2 },
				reference: { max_leaf_nodes: 2 },
				inspection: false
			},
			{
				name: 'fractions',
				worker: { minSamplesSplit: 0.25, minSamplesLeaf: 0.125 },
				reference: { min_samples_split: 0.25, min_samples_leaf: 0.125 },
				inspection: false
			},
			{
				name: 'balanced',
				worker: { classWeight: 'balanced' as const },
				reference: { class_weight: 'balanced' },
				inspection: false
			},
			{
				name: 'weights',
				worker: { classWeight: { A: 2, C: 1.5 } },
				reference: { class_weight: { A: 2, C: 1.5 } },
				inspection: false
			}
		];
		return variants.map((variant): ClassifierCase => ({
			...fixture,
			caseId: `tree-${criterion}-${variant.name}`,
			expandedOnly: true,
			treeInspection: variant.inspection,
			worker: {
				algorithm: 'decision-tree-classifier',
				options: { criterion, ...variant.worker }
			},
			referenceOptions: { criterion, random_state: 7, ...variant.reference },
			probabilityTolerance: 1e-9
		}));
	}),
	{
		...overlapping,
		caseId: 'unpenalised-logit',
		...unpenalisedLogistic
	},
	{
		...multinomialFixture,
		caseId: 'multinomial-l2-lbfgs',
		worker: {
			algorithm: 'logistic-regression',
			options: {
				multiClass: 'multinomial',
				solver: 'lbfgs',
				penalty: 'l2',
				C: 1,
				fitIntercept: true,
				tol: 1e-10,
				maxIter: 10000
			}
		},
		referenceOptions: {
			solver: 'lbfgs',
			C: 1 / 24,
			l1_ratio: 0,
			fit_intercept: true,
			tol: 1e-10,
			max_iter: 10000
		},
		probabilityTolerance: 1e-5,
		parameters: { tolerance: 1e-5, centreCoefficients: true }
	},
	{
		...multinomialFixture,
		caseId: 'multinomial-l1-cd',
		worker: {
			algorithm: 'logistic-regression',
			options: {
				multiClass: 'multinomial',
				solver: 'coordinate_descent',
				penalty: 'l1',
				C: 10,
				fitIntercept: true,
				tol: 1e-8,
				maxIter: 100000
			}
		},
		referenceOptions: {
			solver: 'saga',
			C: 10 / 24,
			l1_ratio: 1,
			fit_intercept: true,
			tol: 1e-12,
			max_iter: 100000
		},
		probabilityTolerance: 1e-4,
		parameters: { tolerance: 1e-3, centreCoefficients: false, zeroPatternThreshold: 1e-3 }
	},
	{
		...multinomialFixture,
		caseId: 'multinomial-none-lbfgs',
		worker: {
			algorithm: 'logistic-regression',
			options: {
				multiClass: 'multinomial',
				solver: 'lbfgs',
				penalty: 'none',
				fitIntercept: true,
				tol: 1e-10,
				maxIter: 10000
			}
		},
		referenceOptions: {
			solver: 'lbfgs',
			C: 'inf',
			fit_intercept: true,
			tol: 1e-10,
			max_iter: 10000
		},
		probabilityTolerance: 1e-5,
		parameters: { tolerance: 1e-4, centreCoefficients: true }
	},
	{
		caseId: 'independent-ovr-heads',
		xTrain: ovrGroups.flatMap((group) => group.rows),
		yTrain: ovrGroups.flatMap((group) => group.rows.map(() => group.label)),
		xPredict: [
			[-1.7, -0.4],
			[1.7, -0.4],
			[0, 1.8],
			[0.3, 0.1],
			[-0.7, 0.4]
		],
		ovrHeadOrder: ['green', 'red', 'blue'],
		...unpenalisedLogistic
	},
	{
		...separable,
		caseId: 'seeded-full-batch',
		worker: {
			algorithm: 'mlp-classifier',
			options: {
				hiddenLayerSizes: [4],
				activation: 'tanh',
				solver: 'sgd',
				learningRate: 0.1,
				maxIter: 150,
				tol: 0,
				randomState: 7
			}
		},
		referenceOptions: {
			hidden_layer_sizes: [4],
			activation: 'tanh',
			solver: 'sgd',
			learning_rate_init: 0.1,
			max_iter: 150,
			tol: 0,
			random_state: 7,
			batch_size: separable.xTrain.length,
			alpha: 0,
			momentum: 0,
			nesterovs_momentum: false,
			shuffle: false,
			n_iter_no_change: 151
		},
		probabilityTolerance: null
	},
	{
		...separable,
		caseId: 'linear-margin',
		worker: {
			algorithm: 'support-vector-classifier',
			options: { kernel: 'linear', C: 1, tol: 1e-4, probability: false }
		},
		referenceOptions: { kernel: 'linear', C: 1, tol: 1e-4, probability: false },
		probabilityTolerance: null
	},
	{
		caseId: 'rbf-signed-margins',
		xTrain: [
			[0, 0],
			[0.1, 0.2],
			[-0.2, 0.1],
			[-0.1, -0.2],
			[1.5, 0],
			[-1.5, 0],
			[0, 1.5],
			[0, -1.5],
			[1, 1],
			[-1, 1],
			[-1, -1],
			[1, -1]
		],
		yTrain: [
			'inner',
			'inner',
			'inner',
			'inner',
			'outer',
			'outer',
			'outer',
			'outer',
			'outer',
			'outer',
			'outer',
			'outer'
		],
		xPredict: [
			[0.05, 0.05],
			[1.2, -0.9],
			[0.73, 0.1],
			[0.79, 0.1]
		],
		worker: {
			algorithm: 'support-vector-classifier',
			options: { kernel: 'rbf', C: 10, gamma: 1, tol: 1e-8, probability: false }
		},
		referenceOptions: { kernel: 'rbf', C: 10, gamma: 1, tol: 1e-8, probability: false },
		probabilityTolerance: null,
		margin: { positiveLabel: 'outer', tolerance: 1e-5 }
	}
];

export function checkClassifierCoverage(ids: readonly string[]): void {
	const expected = catalogue.models
		.filter((model) => model.taskType === 'classification')
		.map((model) => model.id);
	const missing = expected.filter((id) => !ids.includes(id));
	const extra = ids.filter((id) => !expected.includes(id));
	if (missing.length || extra.length)
		throw new Error(
			`Classifier benchmark catalogue mismatch: missing [${missing}], unexpected [${extra}].`
		);
}
