import type {
	NestedCVAlgorithm,
	NestedCVClassifier,
	TrainingOptionsFor,
	TuningSearchSpace
} from '../src/training';

type ModelConfiguration = {
	[A in NestedCVAlgorithm]: {
		readonly name: string;
		readonly algorithm: A;
		readonly type: A extends NestedCVClassifier ? 'classifier' : 'regressor';
		readonly searchSpace: TuningSearchSpace<A>;
		readonly baseOptions?: Partial<TrainingOptionsFor<A>>;
		readonly binaryIrisOnly?: boolean;
	};
}[NestedCVAlgorithm];

export type Model = ModelConfiguration & {
	container?: HTMLElement;
	progress?: HTMLProgressElement;
	status?: HTMLParagraphElement;
};

export const models: Model[] = [
	{
		name: 'Bernoulli Naive Bayes',
		type: 'classifier',
		algorithm: 'bernoulli-nb',
		baseOptions: { binarize: 5.5 },
		searchSpace: { alpha: { kind: 'uniform', min: 0.25, max: 2 } }
	},
	{
		name: 'Decision Tree Classifier',
		type: 'classifier',
		algorithm: 'decision-tree-classifier',
		searchSpace: { maxDepth: { kind: 'integer', min: 2, max: 8 } }
	},
	{
		name: 'Decision Tree Regressor',
		type: 'regressor',
		algorithm: 'decision-tree-regressor',
		searchSpace: { maxDepth: { kind: 'integer', min: 2, max: 8 } }
	},
	{
		name: 'Gaussian Naive Bayes',
		type: 'classifier',
		algorithm: 'gaussian-nb',
		searchSpace: { varSmoothing: { kind: 'log-uniform', min: 1e-12, max: 1e-7 } }
	},
	{
		name: 'K Nearest Neighbors Classifier',
		type: 'classifier',
		algorithm: 'k-neighbors-classifier',
		searchSpace: { nNeighbors: { kind: 'integer', min: 3, max: 9 } }
	},
	{
		name: 'K Nearest Neighbors Regressor',
		type: 'regressor',
		algorithm: 'k-neighbors-regressor',
		searchSpace: { nNeighbors: { kind: 'integer', min: 3, max: 11 } }
	},
	{
		name: 'Linear Regression',
		type: 'regressor',
		algorithm: 'linear-regression',
		baseOptions: { penalty: 'l2', solver: 'ols' },
		searchSpace: { alpha: { kind: 'uniform', min: 0.001, max: 1 } }
	},
	{
		name: 'Logistic Regression',
		type: 'classifier',
		algorithm: 'logistic-regression',
		binaryIrisOnly: true,
		baseOptions: { maxIter: 100, tol: 0, solver: 'sgd' },
		searchSpace: { learningRate: { kind: 'log-uniform', min: 0.005, max: 0.1 } }
	},
	{
		name: 'Multi-Layer Perceptron Classifier',
		type: 'classifier',
		algorithm: 'mlp-classifier',
		baseOptions: { maxIter: 60, randomState: 42 },
		searchSpace: { hiddenLayerSizes: { kind: 'categorical', values: [12, 24] } }
	},
	{
		name: 'Multi-Layer Perceptron Regressor',
		type: 'regressor',
		algorithm: 'mlp-regressor',
		baseOptions: { maxIter: 60, randomState: 42 },
		searchSpace: { hiddenLayerSizes: { kind: 'categorical', values: [12, 24] } }
	},
	{
		name: 'Multinomial Naive Bayes',
		type: 'classifier',
		algorithm: 'multinomial-nb',
		searchSpace: { alpha: { kind: 'uniform', min: 0.1, max: 2 } }
	},
	{
		name: 'Polynomial Regression',
		type: 'regressor',
		algorithm: 'polynomial-regression',
		baseOptions: { penalty: 'l2', solver: 'ols', degree: 2 },
		searchSpace: { alpha: { kind: 'log-uniform', min: 0.001, max: 1 } }
	},
	{
		name: 'Support Vector Classifier',
		type: 'classifier',
		algorithm: 'support-vector-classifier',
		baseOptions: { kernel: 'rbf', probability: true },
		searchSpace: { C: { kind: 'log-uniform', min: 0.1, max: 10 } }
	},
	{
		name: 'Support Vector Regressor',
		type: 'regressor',
		algorithm: 'support-vector-regressor',
		baseOptions: { kernel: 'rbf' },
		searchSpace: { C: { kind: 'log-uniform', min: 0.1, max: 10 } }
	}
];
