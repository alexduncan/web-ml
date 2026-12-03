import type { ClassificationLabel, MatrixLike, NumericTensor } from '../../types';
import { PCA, type PCAOptions, type PCAState } from './pca';
import { LinearRegression } from '../linear/linear-regression';
import { LogisticRegression } from '../linear/logistic-regression';
import { PolynomialRegression } from '../linear/polynomial-regression';
import { MLPClassifier } from '../neural-networks/mlp-classifier';
import { MLPRegressor } from '../neural-networks/mlp-regressor';
import { DecisionTreeClassifier } from '../trees/decision-tree-classifier';
import { DecisionTreeRegressor } from '../trees/decision-tree-regressor';
import { KNeighborsClassifier } from '../distance-based/k-neighbors-classifier';
import { KNeighborsRegressor } from '../distance-based/k-neighbors-regressor';
import { GaussianNB } from '../bayesian/gaussian-nb';
import { BernoulliNB } from '../bayesian/bernoulli-nb';
import { SVC } from '../support-vector-machines/support-vector-classifier';
import { SVR } from '../support-vector-machines/support-vector-regressor';
import { initializeSvmWasm } from '../support-vector-machines/libsvm-wasm';

/** Supported supervised model identifiers for a PCA pipeline. */
export type PCAPipelineEstimatorAlgorithm =
	| 'linear-regression'
	| 'logistic-regression'
	| 'polynomial-regression'
	| 'mlp-regressor'
	| 'mlp-classifier'
	| 'decision-tree-classifier'
	| 'decision-tree-regressor'
	| 'k-neighbors-classifier'
	| 'k-neighbors-regressor'
	| 'gaussian-nb'
	| 'bernoulli-nb'
	| 'support-vector-classifier'
	| 'support-vector-regressor';

/** A fitted estimator that can consume PCA output and export portable state. */
export interface PCAPipelineEstimator {
	predict(features: MatrixLike): PCAPipelinePrediction;
	predictProba?(features: MatrixLike): NumericTensor;
	readonly classes_?: readonly ClassificationLabel[];
	toJSON(): Record<string, unknown>;
}

/** Numeric tensor or class-label output from a pipeline prediction. */
export type PCAPipelinePrediction = readonly ClassificationLabel[] | NumericTensor;

/** Versioned state for a fitted PCA pipeline. */
export interface PCAPipelineState {
	readonly version: 1;
	readonly pca: PCAState;
	readonly estimatorAlgorithm: PCAPipelineEstimatorAlgorithm;
	readonly estimator: Record<string, unknown>;
}

/**
 * Fitted PCA feature transform followed by a supervised estimator.
 *
 * Train with `createTrainingClient().train({ algorithm: 'pca-pipeline', ... })`.
 */
export class PCAPipeline {
	/**
	 * Create a fitted PCA pipeline around a fitted estimator.
	 * @param pca - Fitted feature transformer.
	 * @param estimator - Fitted downstream estimator.
	 * @param estimatorAlgorithm - Discriminator used for portable state restoration.
	 * @returns A pipeline that transforms before prediction.
	 * @throws This constructor does not throw for valid fitted components.
	 * @example
	 * ```ts
	 * const pipeline = new PCAPipeline(pca, estimator, 'linear-regression');
	 * ```
	 */
	constructor(
		readonly pca: PCA,
		readonly estimator: PCAPipelineEstimator,
		readonly estimatorAlgorithm: PCAPipelineEstimatorAlgorithm
	) {}

	/**
	 * Apply PCA then return the downstream estimator's predictions.
	 * @param features - Original-feature input matrix.
	 * @returns The estimator's numeric predictions or class labels.
	 * @throws {Error} If PCA is unfitted or the estimator rejects transformed inputs.
	 * @example
	 * ```ts
	 * const prediction = pipeline.predict([[1, 2, 3]]);
	 * ```
	 */
	predict(features: MatrixLike): PCAPipelinePrediction {
		return this.estimator.predict(this.pca.transform(features)) as PCAPipelinePrediction;
	}

	/**
	 * Apply PCA then return class probabilities when the estimator supports them.
	 * @param features - Original-feature input matrix.
	 * @returns Class-probability matrix.
	 * @throws {Error} If the estimator has no probability API or rejects the input.
	 * @example
	 * ```ts
	 * const probabilities = pipeline.predictProba([[1, 2, 3]]);
	 * ```
	 */
	predictProba(features: MatrixLike): NumericTensor {
		if (!this.estimator.predictProba)
			throw new Error(`${this.estimatorAlgorithm} does not expose predictProba().`);
		return this.estimator.predictProba(this.pca.transform(features));
	}

	get classes_(): readonly ClassificationLabel[] | undefined {
		return this.estimator.classes_;
	}

	/**
	 * Export the fitted transform and estimator as JSON-safe state.
	 * @returns Versioned portable pipeline state.
	 * @throws {Error} If either pipeline step cannot export fitted state.
	 * @example
	 * ```ts
	 * const saved = JSON.stringify(pipeline);
	 * ```
	 */
	toJSON(): PCAPipelineState {
		return {
			version: 1,
			pca: this.pca.toJSON(),
			estimatorAlgorithm: this.estimatorAlgorithm,
			estimator: this.estimator.toJSON()
		};
	}

	/**
	 * Restore a pipeline from validated portable model state.
	 * @param state - JSON value previously returned by `toJSON()`.
	 * @returns A fitted pipeline.
	 * @throws {Error} If state is malformed or the estimator backend cannot initialize.
	 * @example
	 * ```ts
	 * const restored = await PCAPipeline.fromJSON(JSON.parse(saved));
	 * ```
	 */
	static async fromJSON(state: unknown): Promise<PCAPipeline> {
		if (!isRecord(state) || state.version !== 1 || !isRecord(state.estimator))
			throw new Error('Invalid PCA pipeline state: unsupported or missing version.');
		if (!isPipelineEstimatorAlgorithm(state.estimatorAlgorithm))
			throw new Error('Invalid PCA pipeline state: unsupported estimator algorithm.');
		const pca = PCA.fromJSON(state.pca);
		const estimator = await restoreEstimator(state.estimatorAlgorithm, state.estimator);
		return new PCAPipeline(pca, estimator, state.estimatorAlgorithm);
	}
}

/** @internal Restore a pipeline estimator from its discriminator and portable state.
 * @param algorithm - Fitted estimator discriminator.
 * @param state - Serialized estimator state.
 * @returns The restored estimator.
 * @throws {Error} If state is invalid or a required backend cannot initialize.
 * @example
 * ```ts
 * const estimator = await restoreEstimator('linear-regression', state);
 * ```
 */
async function restoreEstimator(
	algorithm: PCAPipelineEstimatorAlgorithm,
	state: Record<string, unknown>
): Promise<PCAPipelineEstimator> {
	switch (algorithm) {
		case 'linear-regression':
			return LinearRegression.fromJSON(state);
		case 'logistic-regression':
			return LogisticRegression.fromJSON(state);
		case 'polynomial-regression':
			return PolynomialRegression.fromJSON(state);
		case 'mlp-classifier':
			return MLPClassifier.fromJSON(state);
		case 'mlp-regressor':
			return MLPRegressor.fromJSON(state);
		case 'decision-tree-classifier':
			return DecisionTreeClassifier.fromJSON(state);
		case 'decision-tree-regressor':
			return DecisionTreeRegressor.fromJSON(state);
		case 'k-neighbors-classifier':
			return KNeighborsClassifier.fromJSON(state);
		case 'k-neighbors-regressor':
			return KNeighborsRegressor.fromJSON(state);
		case 'gaussian-nb':
			return GaussianNB.fromJSON(state);
		case 'bernoulli-nb':
			return BernoulliNB.fromJSON(state);
		case 'support-vector-classifier':
			await initializeSvmWasm();
			return SVC.fromJSON(state);
		case 'support-vector-regressor':
			await initializeSvmWasm();
			return SVR.fromJSON(state);
	}
}

/** @internal Validate a serialized estimator discriminator.
 * @param value - Untrusted discriminator.
 * @returns True for an estimator supported by PCA pipelines.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const supported = isPipelineEstimatorAlgorithm('linear-regression');
 * ```
 */
function isPipelineEstimatorAlgorithm(value: unknown): value is PCAPipelineEstimatorAlgorithm {
	return (
		typeof value === 'string' &&
		[
			'linear-regression',
			'logistic-regression',
			'polynomial-regression',
			'mlp-regressor',
			'mlp-classifier',
			'decision-tree-classifier',
			'decision-tree-regressor',
			'k-neighbors-classifier',
			'k-neighbors-regressor',
			'gaussian-nb',
			'bernoulli-nb',
			'support-vector-classifier',
			'support-vector-regressor'
		].includes(value)
	);
}

/** @internal Check whether a value is an object record.
 * @param value - Value to inspect.
 * @returns True for a non-null, non-array object.
 * @throws This predicate does not throw.
 * @example
 * ```ts
 * const valid = isRecord({ version: 1 });
 * ```
 */
function isRecord(value: unknown): value is Record<string, unknown> {
	return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export type { PCAOptions };
