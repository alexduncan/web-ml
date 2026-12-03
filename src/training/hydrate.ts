import { hydrateKNeighborsClassifier } from '../models/distance-based/k-neighbors-classifier';
import { hydrateKNeighborsRegressor } from '../models/distance-based/k-neighbors-regressor';
import type { NeighborHydrationOrigin } from '../models/distance-based/neighbor-model-state';
import { array } from 'numpy-ts/core';
import { KMeans } from '../models/clustering';
import { PCA } from '../models/dimensionality-reduction';
import { PCAPipeline } from '../models/dimensionality-reduction';
import { LinearRegression, LogisticRegression, PolynomialRegression } from '../models/linear';
import { initializeLinearRegressionWasm } from '../models/linear/linear-regression-wasm';
import { initializeLogisticRegressionWasm } from '../models/linear/logistic-regression-wasm';
import { MLPClassifier, MLPRegressor } from '../models/neural-networks';
import { BernoulliNB, GaussianNB, MultinomialNB } from '../models/bayesian';
import { KNeighborsClassifier, KNeighborsRegressor } from '../models/distance-based';
import { DecisionTreeClassifier, DecisionTreeRegressor } from '../models/trees';
import { initializeSvmWasm } from '../models/support-vector-machines';
import { SVC, SVR } from '../models/support-vector-machines';
import type { ClassificationLabel } from '../metrics';
import { resolvePipelineClassAxis } from './class-label-options';
import { FittedTabularPreprocessor } from './tabular-preprocessing';
import type {
	FittedModelFor,
	TrainingAlgorithm,
	TrainingRequest,
	TrainingRequestFor,
	TrainingResult,
	TrainingTensor
} from './types';

/**
 * Reconstruct the fitted estimator represented by a worker result.
 *
 * @param request - The request that produced the result.
 * @param result - Portable worker result state.
 * @returns The fitted estimator, or the PCA result object for PCA.
 * @throws {Error} If the result does not match the requested algorithm or SVM WASM cannot initialize.
 * @example
 * ```ts
 * const model = await hydrateTrainingResult(request, portableResult);
 * ```
 */
export async function hydrateTrainingResult<A extends TrainingAlgorithm>(
	request: TrainingRequestFor<A>,
	result: TrainingResult
): Promise<FittedModelFor<A>> {
	return (await hydrateAny(
		request as TrainingRequest,
		result,
		'untrusted-state'
	)) as FittedModelFor<A>;
}

/** Hydrate a result with provenance chosen by an internal delivery branch.
 * @param request - Request corresponding to the result.
 * @param result - Portable result state.
 * @param origin - Local delivery provenance.
 * @returns The hydrated model.
 * @throws {Error} If the state is malformed.
 * @example
 * ```ts
 * await hydrateTrainingResultWithOrigin(request, result, 'worker-result');
 * ```
 * @internal
 */
export async function hydrateTrainingResultWithOrigin<A extends TrainingAlgorithm>(
	request: TrainingRequestFor<A>,
	result: TrainingResult,
	origin: NeighborHydrationOrigin
): Promise<FittedModelFor<A>> {
	return (await hydrateAny(request as TrainingRequest, result, origin)) as FittedModelFor<A>;
}

/**
 * Restore the tabular transformer stored beside a portable result.
 *
 * @param result - Portable ordinary or tuning result.
 * @returns The validated transformer, or `undefined` for dense and legacy results.
 * @throws {TrainingError} With `invalid-request` when a stored snapshot is malformed.
 * @example
 * ```ts
 * const preprocessor = restoreTabularPreprocessor(portableResult);
 * ```
 * @internal
 */
export function restoreTabularPreprocessor(
	result: TrainingResult
): FittedTabularPreprocessor | undefined {
	const fitted = result.algorithm === 'hyperparameter-tuning' ? result.bestResult : result;
	return fitted.preprocessorState === undefined
		? undefined
		: FittedTabularPreprocessor.fromJSON(fitted.preprocessorState);
}

async function hydrateAny(
	request: TrainingRequest,
	result: TrainingResult,
	origin: NeighborHydrationOrigin
): Promise<unknown> {
	if (request.algorithm === 'hyperparameter-tuning') {
		if (result.algorithm !== 'hyperparameter-tuning')
			throw new Error(`Expected hyperparameter-tuning result, received ${result.algorithm}.`);
		if (request.targetAlgorithm !== result.targetAlgorithm)
			throw new Error(
				`Expected ${request.targetAlgorithm} tuning result, received ${result.targetAlgorithm}.`
			);
		const candidate =
			request.targetAlgorithm === 'pca-pipeline'
				? tunedPipelineRequest(request, result.bestParams)
				: ({
						...request,
						algorithm: request.targetAlgorithm,
						options: result.bestParams
					} as unknown as TrainingRequest);
		// Validate the stored snapshot first so a malformed one never leaves a native model behind.
		const preprocessor = restoreTabularPreprocessor(result);
		const bestModel = await hydrateAny(candidate, result.bestResult, origin);
		if (result.bestDecisionThreshold !== undefined)
			try {
				applyDecisionThreshold(
					bestModel,
					result.bestDecisionThreshold,
					result.decisionThresholdPositiveLabel
				);
			} catch (error) {
				(bestModel as { dispose?: () => void } | undefined)?.dispose?.();
				throw error;
			}
		return {
			algorithm: result.targetAlgorithm,
			bestModel,
			bestParams: result.bestParams,
			bestScore: result.bestScore,
			...(result.bestDecisionThreshold === undefined
				? {}
				: {
						bestDecisionThreshold: result.bestDecisionThreshold,
						decisionThresholdPositiveLabel: result.decisionThresholdPositiveLabel
					}),
			trials: result.trials,
			...(result.bestTrialId === undefined ? {} : { bestTrialId: result.bestTrialId }),
			...(preprocessor
				? {
						preprocessor,
						featureNamesOut: preprocessor.featureNamesOut,
						outputColumns: preprocessor.outputColumns
					}
				: {})
		};
	}
	if (request.algorithm !== result.algorithm)
		throw new Error(`Expected ${request.algorithm} result, received ${result.algorithm}.`);
	if ('modelState' in result) {
		switch (result.algorithm) {
			case 'polynomial-regression':
				return PolynomialRegression.fromJSON(result.modelState);
			case 'decision-tree-classifier':
				return DecisionTreeClassifier.fromJSON(result.modelState);
			case 'decision-tree-regressor':
				return DecisionTreeRegressor.fromJSON(result.modelState);
			case 'k-neighbors-classifier':
				return hydrateKNeighborsClassifier(result.modelState, origin);
			case 'k-neighbors-regressor':
				return hydrateKNeighborsRegressor(result.modelState, origin);
			case 'gaussian-nb':
				return GaussianNB.fromJSON(result.modelState);
			case 'multinomial-nb':
				return MultinomialNB.fromJSON(result.modelState);
			case 'bernoulli-nb':
				return BernoulliNB.fromJSON(result.modelState);
		}
	}
	if (request.algorithm === 'pca-pipeline') {
		if (result.algorithm !== 'pca-pipeline')
			throw new Error(`Expected PCA pipeline result, received ${result.algorithm}.`);
		const pcaRequest = {
			algorithm: 'pca' as const,
			options: request.pcaOptions,
			data: { ...request.data, targetCount: 0, batches: (async function* () {})() }
		};
		const pca = await hydrateAny(
			pcaRequest,
			{
				...result.pca,
				transformed: { data: new Float64Array(0), shape: [0, 0] }
			},
			origin
		);
		const estimatorRequest = {
			...request.estimator,
			data: { ...request.data, batches: (async function* () {})() }
		} as TrainingRequest;
		const estimator = await hydrateAny(estimatorRequest, result.estimator, origin);
		return new PCAPipeline(
			pca as PCA,
			estimator as import('../models/dimensionality-reduction/pca-pipeline').PCAPipelineEstimator,
			request.estimator
				.algorithm as import('../models/dimensionality-reduction/pca-pipeline').PCAPipelineEstimatorAlgorithm
		);
	}
	let model: unknown;
	switch (result.algorithm) {
		case 'linear-regression':
			await initializeLinearRegressionWasm();
			model = LinearRegression.fromJSON({
				params: (request.options as Record<string, unknown>) ?? {},
				weights: Array.from(result.coefficients.data),
				bias: result.intercept,
				history: result.history
			});
			break;
		case 'logistic-regression':
			await initializeLogisticRegressionWasm();
			model = LogisticRegression.fromJSON({
				params: (request.options as Record<string, unknown>) ?? {},
				classes: [
					...((request as Extract<TrainingRequest, { algorithm: 'logistic-regression' }>)
						.classLabels ?? [0, 1])
				],
				weights:
					result.coefficients.shape.length === 1
						? Array.from(result.coefficients.data)
						: tensorAsNestedArray(result.coefficients),
				bias: result.intercept,
				biases: result.intercepts ? Array.from(result.intercepts.data) : [result.intercept],
				trainingHistory: result.history
			});
			break;
		case 'mlp-regressor':
			model = MLPRegressor.fromJSON(
				mlpState(
					(request.options as Record<string, unknown>) ?? {},
					result.layers,
					result.history,
					result.validationLossCurve,
					result.stopReason
				)
			);
			break;
		case 'mlp-classifier':
			model = MLPClassifier.fromJSON({
				...mlpState(
					(request.options as Record<string, unknown>) ?? {},
					result.layers,
					result.history,
					result.validationLossCurve,
					result.stopReason
				),
				classes: [
					...(request as Extract<TrainingRequest, { algorithm: 'mlp-classifier' }>)
						.classLabels
				]
			});
			break;
		case 'k-means': {
			const centers = tensorAsArray(result.clusterCenters);
			const model = new KMeans(
				(request as Extract<TrainingRequest, { algorithm: 'k-means' }>).options
			);
			model.clusterCenters_ = centers;
			model.labels_ = array(Array.from(result.labels.data), 'int32');
			model.inertia_ = result.inertia;
			model.nIter_ = result.iterations;
			return model;
		}
		case 'pca':
			return PCA.fromTrainingResult(
				(request as Extract<TrainingRequest, { algorithm: 'pca' }>).options ?? {},
				{
					components_: tensorAsArray(result.components),
					explained_variance_: tensorAsArray(result.explainedVariance),
					explained_variance_ratio_: tensorAsArray(result.explainedVarianceRatio),
					singular_values_: tensorAsArray(result.singularValues),
					mean_: tensorAsArray(result.mean),
					standard_deviation_: tensorAsArray(result.standardDeviation),
					transformed: tensorAsArray(result.transformed)
				}
			);
		case 'support-vector-classifier':
			await initializeSvmWasm();
			model = SVC.fromModelState(result.model);
			break;
		case 'support-vector-regressor':
			await initializeSvmWasm();
			model = SVR.fromModelState(result.model);
			break;
	}
	return model;
}

/** Attach a selected cutoff to a classifier or PCA pipeline's estimator.
 * @param model - Hydrated winning model.
 * @param threshold - Validation-selected probability cutoff.
 * @param positiveLabel - Label treated as positive.
 * @returns Nothing; updates the hydrated model's prediction behavior.
 * @throws {Error} If the hydrated result is not an object.
 * @example
 * ```ts
 * applyDecisionThreshold(bestModel, 0.7, 'positive');
 * ```
 * @internal
 */
function applyDecisionThreshold(
	model: unknown,
	threshold: number,
	positiveLabel: ClassificationLabel | undefined
): void {
	if (!model || typeof model !== 'object')
		throw new Error('Threshold-tuned result did not hydrate to a classifier.');
	const candidate = model as { readonly estimator?: unknown };
	const estimator = candidate.estimator ?? model;
	if (!estimator || typeof estimator !== 'object')
		throw new Error('Threshold-tuned result did not hydrate to a classifier.');
	const classifier = estimator as {
		decisionThreshold?: number;
		decisionThresholdPositiveLabel?: ClassificationLabel;
	};
	classifier.decisionThreshold = threshold;
	classifier.decisionThresholdPositiveLabel = positiveLabel;
}

/** Rebuild the candidate request represented by a pipeline tuning winner.
 * @param request - Original pipeline tuning request.
 * @param params - Effective winning namespaced option values.
 * @returns An ordinary pipeline training request for hydration.
 * @throws {Error} If the winner lacks its downstream estimator configuration.
 * @example
 * ```ts
 * const candidate = tunedPipelineRequest(request, result.bestParams);
 * ```
 * @internal
 */
function tunedPipelineRequest(
	request: Extract<TrainingRequest, { algorithm: 'hyperparameter-tuning' }>,
	params: Readonly<Record<string, unknown>>
): TrainingRequest {
	if (!request.pipelineEstimator)
		throw new Error('Tuned PCA pipeline result is missing its estimator configuration.');
	const axis = resolvePipelineClassAxis(
		request.classLabels,
		(request.pipelineEstimator as { readonly classLabels?: readonly ClassificationLabel[] })
			.classLabels
	);
	const pcaOverrides: Record<string, unknown> = {};
	const estimatorOverrides: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(params)) {
		if (key.startsWith('pca.')) pcaOverrides[key.slice(4)] = value;
		else if (key.startsWith('estimator.')) estimatorOverrides[key.slice(10)] = value;
	}
	return {
		algorithm: 'pca-pipeline',
		data: request.data,
		pcaOptions: {
			...(request.baseOptions as { readonly pcaOptions?: object } | undefined)?.pcaOptions,
			...pcaOverrides
		},
		estimator: {
			...request.pipelineEstimator,
			...(axis ? { classLabels: axis } : {}),
			options: {
				...(request.pipelineEstimator.options as Record<string, unknown> | undefined),
				...((request.baseOptions as { readonly estimatorOptions?: object } | undefined)
					?.estimatorOptions ?? {}),
				...estimatorOverrides
			}
		}
	} as TrainingRequest;
}

function tensorAsArray(tensor: TrainingTensor): ReturnType<typeof array> {
	const flat = Array.from(tensor.data);
	if (tensor.shape.length === 1) return array(flat);
	if (tensor.shape.length === 2) {
		const [rows, columns] = tensor.shape;
		return array(
			Array.from({ length: rows! }, (_, row) =>
				flat.slice(row * columns!, (row + 1) * columns!)
			)
		);
	}
	throw new Error(
		'Only one- and two-dimensional training tensors are supported during hydration.'
	);
}

function mlpState(
	options: Record<string, unknown>,
	layers: readonly { weights: TrainingTensor; biases: TrainingTensor }[],
	history: readonly { loss: number }[],
	validationLossCurve?: readonly number[],
	stopReason?: string
): Record<string, unknown> {
	return {
		params: options,
		coefs: layers.map((layer) => tensorAsNestedArray(layer.weights)),
		intercepts: layers.map((layer) => Array.from(layer.biases.data)),
		lossCurve: history.map(({ loss }) => loss),
		validationLossCurve: validationLossCurve ? [...validationLossCurve] : null,
		nIter: history.length,
		stopReason:
			stopReason === 'max-iter' || stopReason === 'tol' || stopReason === 'early-stopping'
				? stopReason
				: null
	};
}

function tensorAsNestedArray(tensor: TrainingTensor): number[][] {
	const flat = Array.from(tensor.data);
	const [rows, columns] = tensor.shape;
	if (columns === undefined) return [flat];
	return Array.from({ length: rows! }, (_, row) =>
		flat.slice(row * columns, (row + 1) * columns)
	);
}
