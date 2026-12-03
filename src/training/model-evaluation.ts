import { array, reshape, type NDArrayCore } from 'numpy-ts/core';
import type {
	ClassificationLabel,
	Classifier,
	MatrixLike,
	NumericTensorInput,
	Regressor,
	VectorLike
} from '../types';
import type {
	ClassificationMetrics,
	ClassifierEvaluationOptions,
	EvaluationOptions,
	ProbabilitySource,
	RegressionMetrics
} from '../metrics/types';
import { evaluateClassification } from '../metrics/classification-report';
import { evaluateRegression } from '../metrics/regression-report';
import { PCAPipeline } from '../models/dimensionality-reduction/pca-pipeline';
import { LogisticRegression } from '../models/linear/logistic-regression';
import { LinearRegression } from '../models/linear/linear-regression';
import { PolynomialRegression } from '../models/linear/polynomial-regression';
import { DecisionTreeClassifier } from '../models/trees/decision-tree-classifier';
import { KNeighborsClassifier } from '../models/distance-based/k-neighbors-classifier';
import { MLPClassifier } from '../models/neural-networks/mlp-classifier';
import { GaussianNB } from '../models/bayesian/gaussian-nb';
import { BernoulliNB } from '../models/bayesian/bernoulli-nb';
import { MultinomialNB } from '../models/bayesian/multinomial-nb';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import type { FittedModelFor } from './types';
import type { NestedCVClassifier, NestedCVRegressor } from './cross-validation';
import { TrainingError } from './errors';

type ClassifierModel = FittedModelFor<NestedCVClassifier> | PCAPipeline;
type RegressorModel = FittedModelFor<NestedCVRegressor> | PCAPipeline;
interface DenseInput {
	readonly values: Float64Array;
	readonly rows: number;
	readonly columns: number;
}
const evaluationChunkSize = 4096;

/** Decode dataset indices using the request's snapshotted vocabulary. @internal */
export function decodeClassificationTargets(
	indices: Float64Array,
	classLabels: readonly ClassificationLabel[]
): ClassificationLabel[] {
	const labels = [...classLabels];
	return Array.from(indices, (index) => {
		if (!Number.isInteger(index) || index < 0 || index >= labels.length)
			throw new Error('Target index is outside classLabels.');
		return labels[index]!;
	});
}

/** Align supplied probability columns to another label order. @internal */
export function alignProbabilityColumns(
	values: Float64Array,
	rows: number,
	from: readonly ClassificationLabel[],
	to: readonly ClassificationLabel[]
): Float64Array {
	if (
		!Number.isSafeInteger(rows) ||
		rows < 1 ||
		values.length !== rows * from.length ||
		new Set(from).size !== from.length ||
		new Set(to).size !== to.length
	)
		throw new Error('Invalid probability axes.');
	const output = new Float64Array(rows * to.length);
	for (let col = 0; col < from.length; col++) {
		const destination = to.indexOf(from[col]!);
		if (destination < 0) throw new Error('Probability class is absent from the target axis.');
		for (let row = 0; row < rows; row++)
			output[row * to.length + destination] = values[row * from.length + col]!;
	}
	return output;
}

function dense(input: MatrixLike | VectorLike, vectorAllowed: boolean): DenseInput {
	if ('shape' in input) {
		const tensor = input as NumericTensorInput;
		if (
			(tensor.ndim !== 2 && !(vectorAllowed && tensor.ndim === 1)) ||
			tensor.ndim !== tensor.shape.length ||
			tensor.shape.some((v) => !Number.isSafeInteger(v) || v < 1)
		)
			throw new Error('Invalid tensor shape.');
		const rows = tensor.shape[0]!,
			columns = tensor.ndim === 1 ? 1 : tensor.shape[1]!;
		if (!Number.isSafeInteger(rows * columns) || tensor.size !== rows * columns)
			throw new Error('Invalid tensor size.');
		const values = new Float64Array(tensor.size);
		for (let i = 0; i < values.length; i++) {
			const value = tensor.iget(i);
			if (typeof value !== 'number' && typeof value !== 'bigint')
				throw new Error('Complex values are unsupported.');
			values[i] = Number(value);
			if (!Number.isFinite(values[i])) throw new Error('Values must be finite.');
		}
		return { values, rows, columns };
	}
	if (input.length === 0) throw new Error('Inputs must be nonempty.');
	const first = input[0];
	if (typeof first === 'number') {
		if (!vectorAllowed) throw new Error('Features must be a matrix.');
		const values = Float64Array.from(input as ArrayLike<number>);
		if (values.some((v) => !Number.isFinite(v))) throw new Error('Values must be finite.');
		return { values, rows: values.length, columns: 1 };
	}
	const rows = input as readonly ArrayLike<number>[],
		columns = first?.length ?? 0;
	if (!columns || rows.some((row) => row.length !== columns))
		throw new Error('Invalid matrix shape.');
	const values = new Float64Array(rows.length * columns);
	for (let row = 0; row < rows.length; row++)
		for (let column = 0; column < columns; column++) {
			const value = rows[row]![column]!;
			if (!Number.isFinite(value)) throw new Error('Values must be finite.');
			values[row * columns + column] = value;
		}
	return { values, rows: rows.length, columns };
}

function classifierModel(model: ClassifierModel): {
	estimator: Classifier;
	pipeline?: PCAPipeline;
} {
	const estimator = model instanceof PCAPipeline ? model.estimator : model;
	if (!Array.isArray(estimator.classes_)) throw new Error('Expected a fitted classifier.');
	return {
		estimator: estimator as Classifier,
		...(model instanceof PCAPipeline ? { pipeline: model } : {})
	};
}
function regressorModel(model: RegressorModel): { estimator: Regressor; pipeline?: PCAPipeline } {
	const estimator = model instanceof PCAPipeline ? model.estimator : model;
	if ('classes_' in estimator && Array.isArray(estimator.classes_))
		throw new Error('Expected a fitted regressor.');
	return {
		estimator: estimator as Regressor,
		...(model instanceof PCAPipeline ? { pipeline: model } : {})
	};
}
function probabilitySource(estimator: Classifier): ProbabilitySource | undefined {
	if (estimator instanceof SVC) return estimator.probability ? 'platt' : undefined;
	if (estimator instanceof DecisionTreeClassifier) return 'leaf-frequency';
	if (estimator instanceof KNeighborsClassifier) return 'neighbor-vote';
	if (estimator instanceof MLPClassifier) return 'network-output';
	if (
		estimator instanceof LogisticRegression ||
		estimator instanceof GaussianNB ||
		estimator instanceof BernoulliNB ||
		estimator instanceof MultinomialNB
	)
		return 'native';
	throw new Error('Unsupported classifier type.');
}

/** State used by the synchronous and yielding classification extraction drivers. @internal */
export interface ClassificationExtraction {
	readonly estimator: Classifier;
	readonly pipeline?: PCAPipeline;
	readonly features: DenseInput;
	readonly classes: readonly ClassificationLabel[];
	readonly multiLabel: boolean;
	readonly positiveLabel?: ClassificationLabel;
	readonly predictions: ClassificationLabel[] | Uint8Array;
	readonly probabilities?: Float64Array;
	readonly probabilitySource?: ProbabilitySource;
	readonly decisionScores?: Float64Array;
}

/** Prepare preallocated buffers for chunked classifier prediction. @internal */
export function createClassificationExtraction(
	model: ClassifierModel,
	features: DenseInput,
	positiveLabel?: ClassificationLabel,
	options: { readonly probabilities?: boolean; readonly decisionScores?: boolean } = {}
): ClassificationExtraction {
	const { estimator, pipeline } = classifierModel(model),
		classes = [...estimator.classes_];
	if (!classes.length) throw new Error('Classifier must be fitted.');
	const multiLabel = estimator instanceof LogisticRegression && estimator.multiLabel;
	if ((multiLabel || classes.length > 2) && positiveLabel !== undefined)
		throw new Error('Positive label is only valid for binary classification.');
	const positive =
		!multiLabel && classes.length <= 2
			? (positiveLabel ?? classes[classes.length === 1 ? 0 : 1]!)
			: undefined;
	if (positive !== undefined && !classes.includes(positive))
		throw new Error('Unknown positive label.');
	const source = probabilitySource(estimator);
	return {
		estimator,
		pipeline,
		features,
		classes,
		multiLabel,
		positiveLabel: positive,
		predictions: multiLabel ? new Uint8Array(features.rows * classes.length) : [],
		...(source && options.probabilities !== false
			? {
					probabilities: new Float64Array(features.rows * classes.length),
					probabilitySource: source
				}
			: {}),
		...(options.decisionScores !== false && estimator instanceof SVC && classes.length === 2
			? { decisionScores: new Float64Array(features.rows) }
			: {})
	};
}

/** Fill at most 4096 rows of preallocated classifier output. @internal */
export function extractClassificationStep(
	state: ClassificationExtraction,
	start: number,
	skipPredictions = false,
	allocation: <T>(allocate: () => T) => T = (allocate) => allocate()
): number {
	const { estimator, features, classes } = state,
		count = Math.min(evaluationChunkSize, features.rows - start),
		width = classes.length;
	if (!Number.isInteger(start) || start < 0 || count < 1)
		throw new Error('Invalid chunk offset.');
	const source = allocation(() =>
		array(
			features.values.subarray(start * features.columns, (start + count) * features.columns)
		)
	);
	let original: NDArrayCore;
	try {
		original = allocation(() => reshape(source, [count, features.columns]) as NDArrayCore);
	} catch (error) {
		source.dispose();
		throw error;
	}
	let transformed: ReturnType<PCAPipeline['pca']['transform']> | undefined;
	try {
		transformed = state.pipeline?.pca.transform(original);
		const x = transformed ?? original;
		if (!skipPredictions && state.multiLabel) {
			const rows = (estimator as LogisticRegression).predictMultiLabel(x);
			if (rows.length !== count) throw new Error('Prediction shape mismatch.');
			for (let row = 0; row < count; row++)
				for (const label of rows[row]!) {
					const col = classes.indexOf(label);
					if (col < 0) throw new Error('Unknown predicted label.');
					(state.predictions as Uint8Array)[(start + row) * width + col] = 1;
				}
		} else if (!skipPredictions) {
			const rows = estimator.predict(x);
			if (rows.length !== count) throw new Error('Prediction shape mismatch.');
			for (let row = 0; row < count; row++) {
				const label = rows[row]!;
				if (typeof label === 'number' && !Number.isFinite(label))
					throw new TrainingError('numerical-failure', 'Invalid predicted label.');
				(state.predictions as ClassificationLabel[])[start + row] = label;
			}
		}
		if (state.probabilities) {
			const probabilities = state.multiLabel
				? (estimator as LogisticRegression).predictProbabilities(x)
				: estimator.predictProba!(x);
			try {
				if (
					probabilities.ndim !== 2 ||
					probabilities.shape[0] !== count ||
					probabilities.shape[1] !== width ||
					probabilities.size !== count * width
				)
					throw new Error('Probability shape mismatch.');
				for (let row = 0; row < count; row++) {
					let sum = 0;
					for (let col = 0; col < width; col++) {
						const value = Number(probabilities.iget(row * width + col));
						if (!Number.isFinite(value) || value < 0 || (state.multiLabel && value > 1))
							throw new TrainingError(
								'numerical-failure',
								'Invalid probability output.'
							);
						state.probabilities[(start + row) * width + col] = value;
						sum += value;
					}
					if (!Number.isFinite(sum))
						throw new TrainingError('numerical-failure', 'Invalid probability sum.');
					if (!state.multiLabel)
						for (let col = 0; col < width; col++) {
							const i = (start + row) * width + col;
							state.probabilities[i] = sum
								? state.probabilities[i]! / sum
								: 1 / width;
						}
				}
			} finally {
				probabilities.dispose();
			}
		}
		if (state.decisionScores) {
			const scores = (estimator as SVC).binaryDecisionScores(x, state.positiveLabel!);
			if (scores.length !== count || scores.some((v) => !Number.isFinite(v)))
				throw new TrainingError('numerical-failure', 'Invalid decision scores.');
			state.decisionScores.set(scores, start);
		}
		return start + count;
	} finally {
		if (transformed !== original && transformed !== source) transformed?.dispose();
		if (original !== source) original.dispose();
		source.dispose();
	}
}

/** Evaluate a fitted classifier without taking ownership of it.
 * @param model - Fitted classifier or classifier pipeline.
 * @param features - Held-out feature matrix.
 * @param targets - Decoded labels or row-major multi-label indicators.
 * @param options - Positive-label and complete-metric options.
 * @returns A classification report.
 * @throws {Error} If the model, inputs or predictions are invalid.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, createTrainingClient, evaluateClassifier } from 'web-ml';
 *
 * const data = new ArrayDatasetProvider(4, 1, 1,
 *   new Float64Array([0, 1, 2, 3]), new Float64Array([0, 0, 1, 1]));
 * const { model } = await createTrainingClient().train({
 *   algorithm: 'decision-tree-classifier', classLabels: ['no', 'yes'], data
 * }).result;
 * const report = evaluateClassifier(model, [[0], [3]], ['no', 'yes']);
 * console.log(report.accuracy);
 * ```
 */
export function evaluateClassifier(
	model: ClassifierModel,
	features: MatrixLike,
	targets: readonly ClassificationLabel[] | Uint8Array,
	options: ClassifierEvaluationOptions = {}
): ClassificationMetrics {
	const state = createClassificationExtraction(
		model,
		dense(features, false),
		options.positiveLabel
	);
	if (
		targets.length !== state.features.rows * (state.multiLabel ? state.classes.length : 1) ||
		(state.multiLabel && !(targets instanceof Uint8Array))
	)
		throw new Error('Target shape mismatch.');
	for (let next = 0; next < state.features.rows;) next = extractClassificationStep(state, next);
	if (state.multiLabel)
		return evaluateClassification({
			task: 'multi-label',
			classes: state.classes,
			yTrue: targets as Uint8Array,
			yPred: state.predictions as Uint8Array,
			probabilities: state.probabilities,
			completeMetrics: options.completeMetrics
		});
	return evaluateClassification({
		task: 'single-label',
		classes: state.classes,
		yTrue: targets as readonly ClassificationLabel[],
		yPred: state.predictions as ClassificationLabel[],
		probabilities: state.probabilities,
		probabilitySource: state.probabilitySource,
		binaryDecisionScores: state.decisionScores,
		positiveLabel: state.positiveLabel,
		completeMetrics: options.completeMetrics
	});
}

/** State used by the synchronous and yielding regression extraction drivers. @internal */
export interface RegressionExtraction {
	readonly estimator: Regressor;
	readonly pipeline?: PCAPipeline;
	readonly features: DenseInput;
	readonly outputCount: number;
	readonly predictions: Float64Array;
	transformedFeatureCount: number;
}

/** Prepare preallocated buffers for chunked regression prediction. @internal */
export function createRegressionExtraction(
	model: RegressorModel,
	features: DenseInput,
	outputCount: number
): RegressionExtraction {
	const { estimator, pipeline } = regressorModel(model);
	if (!Number.isSafeInteger(outputCount) || outputCount < 1)
		throw new Error('Invalid output count.');
	return {
		estimator,
		pipeline,
		features,
		outputCount,
		predictions: new Float64Array(features.rows * outputCount),
		transformedFeatureCount: features.columns
	};
}

/** Fill at most 4096 rows of preallocated regression output. @internal */
export function extractRegressionStep(state: RegressionExtraction, start: number): number {
	const { features, estimator, outputCount } = state,
		count = Math.min(evaluationChunkSize, features.rows - start);
	if (!Number.isInteger(start) || start < 0 || count < 1)
		throw new Error('Invalid chunk offset.');
	const source = array(
		features.values.subarray(start * features.columns, (start + count) * features.columns)
	);
	const original = reshape(source, [count, features.columns]) as NDArrayCore;
	let transformed: ReturnType<PCAPipeline['pca']['transform']> | undefined;
	try {
		transformed = state.pipeline?.pca.transform(original);
		const x = transformed ?? original;
		state.transformedFeatureCount = x.shape[1]!;
		const predictions = estimator.predict(x);
		try {
			if (
				predictions.size !== count * outputCount ||
				predictions.shape[0] !== count ||
				!(
					(predictions.ndim === 1 && outputCount === 1) ||
					(predictions.ndim === 2 && predictions.shape[1] === outputCount)
				)
			)
				throw new Error('Prediction shape mismatch.');
			for (let i = 0; i < predictions.size; i++) {
				const value = Number(predictions.iget(i));
				if (!Number.isFinite(value))
					throw new TrainingError('numerical-failure', 'Invalid regression prediction.');
				state.predictions[start * outputCount + i] = value;
			}
		} finally {
			predictions.dispose();
		}
		return start + count;
	} finally {
		transformed?.dispose();
		source.dispose();
	}
}

/** Return the adjusted-R² predictor count for an eligible fitted model. @internal */
export function adjustedR2FeatureCount(state: RegressionExtraction): number | undefined {
	const { estimator, outputCount, transformedFeatureCount } = state;
	if (outputCount !== 1) return undefined;
	if (estimator instanceof LinearRegression)
		return estimator.solver === 'ols' && estimator.penalty === 'none' && estimator.fitIntercept
			? transformedFeatureCount
			: undefined;
	if (estimator instanceof PolynomialRegression) {
		const params = estimator.getParams();
		if (
			params.solver !== 'ols' ||
			params.penalty !== 'none' ||
			!(params.fitIntercept || estimator.includeBias)
		)
			return undefined;
		return estimator.nOutputFeatures_ - Number(estimator.includeBias);
	}
	return undefined;
}

/** Evaluate a fitted regressor without taking ownership of it.
 * @param model - Fitted regressor or regression pipeline.
 * @param features - Held-out feature matrix.
 * @param targets - Vector or matrix of held-out targets.
 * @param options - Complete-metric options.
 * @returns A regression report.
 * @throws {Error} If the model, inputs or predictions are invalid.
 * @example
 * ```ts
 * import { ArrayDatasetProvider, createTrainingClient, evaluateRegressor } from 'web-ml';
 *
 * const data = new ArrayDatasetProvider(4, 1, 1,
 *   new Float64Array([0, 1, 2, 3]), new Float64Array([1, 3, 5, 7]));
 * const { model } = await createTrainingClient().train({
 *   algorithm: 'linear-regression', options: { solver: 'ols' }, data
 * }).result;
 * const report = evaluateRegressor(model, [[4], [5]], [9, 11]);
 * console.log(report.r2);
 * ```
 */
export function evaluateRegressor(
	model: RegressorModel,
	features: MatrixLike,
	targets: MatrixLike | VectorLike,
	options: EvaluationOptions = {}
): RegressionMetrics {
	const featureData = dense(features, false),
		targetData = dense(targets, true);
	if (featureData.rows !== targetData.rows) throw new Error('Target shape mismatch.');
	const state = createRegressionExtraction(model, featureData, targetData.columns);
	for (let next = 0; next < state.features.rows;) next = extractRegressionStep(state, next);
	return evaluateRegression({
		yTrue: targetData.values,
		yPred: state.predictions,
		sampleCount: featureData.rows,
		outputCount: targetData.columns,
		completeMetrics: options.completeMetrics,
		adjustedR2FeatureCount: adjustedR2FeatureCount(state)
	});
}
