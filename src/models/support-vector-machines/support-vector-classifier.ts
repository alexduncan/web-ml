import { array, type NDArrayCore } from 'numpy-ts/core';
import type {
	Classifier,
	ClassificationLabel,
	ClassWeight,
	FitOptions,
	MatrixLike,
	NumericTensor,
	VectorLike
} from '../../types';
import type { SVCOptions, SVMKernel, SVMModelState } from './types';
import {
	decisionThresholdState,
	restoreDecisionThreshold,
	thresholdedPrediction
} from '../../core/classification-threshold';
import {
	disposeSVM,
	extractSVMLabels,
	fitSVCEstimator,
	predictSVM,
	restoreSVMState,
	validateSVMOptions,
	svmStateMatrix,
	svmStateToJSON
} from './adapter';

/**
 * Support Vector Classifier (SVC) based on LIBSVM.
 *
 * Finds the optimal separating hyperplane that maximizes the margin between classes
 * using LIBSVM's C-SVC implementation.
 *
 * Primal optimization problem:
 * $$ \min_{w, b, \xi} \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^n \xi_i \quad \text{s.t.} \quad y_i(w^T \phi(x_i) + b) \ge 1 - \xi_i, \quad \xi_i \ge 0 $$
 *
 * Dual formulation:
 * $$ \max_{\alpha} \sum_{i=1}^n \alpha_i - \frac{1}{2} \sum_{i=1}^n \sum_{j=1}^n \alpha_i \alpha_j y_i y_j K(x_i, x_j) \quad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^n \alpha_i y_i = 0 $$
 *
 * Supported kernels:
 * - Linear: $K(x, x') = x^T x'$
 * - Polynomial: $K(x, x') = (\gamma x^T x' + \text{coef0})^d$
 * - Radial Basis Function (RBF): $K(x, x') = \exp(-\gamma \|x - x'\|_2^2)$
 * - Sigmoid: $K(x, x') = \tanh(\gamma x^T x' + \text{coef0})$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 * const X = [[0, 0], [1, 1], [0, 1], [1, 0]];
 * const run = createTrainingClient().train({
 *   algorithm: 'support-vector-classifier', options: { kernel: 'rbf', C: 1.0, probability: true },
 *   classLabels: ['A', 'B'],
 *   data: { sampleCount: 4, featureCount: 2, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 4, features: new Float64Array([0, 0, 1, 1, 0, 1, 1, 0]), targets: new Float64Array([0, 0, 1, 1]) };
 *   })() }
 * });
 * const { model } = await run.result;
 *
 * const preds = model.predict([[0.1, 0.2]]);
 * console.log('Prediction:', preds[0]);
 * console.log('Accuracy:', model.score(X, y));
 * model.dispose();
 * ```
 */
export class SVC implements Classifier<SVCOptions> {
	decisionThreshold?: number;
	decisionThresholdPositiveLabel?: ClassificationLabel;
	readonly C: number;
	readonly kernel: SVMKernel;
	readonly degree: number;
	readonly gamma: SVCOptions['gamma'];
	readonly coef0: number;
	readonly tol: number;
	readonly classWeight: ClassWeight;
	readonly probability: boolean;

	private classes: ClassificationLabel[] = [];
	private nativeHandle?: number;
	private modelState?: SVMModelState;

	/**
	 * Create an SVC estimator.
	 *
	 * @param options - Hyperparameters supported by LIBSVM C-SVC.
	 * @returns A new untrained classifier.
	 * @throws {Error} If hyperparameters are out of range.
	 * @example
	 * ```ts
	 * const classifier = new SVC({ kernel: 'linear', C: 2 });
	 * ```
	 */
	constructor(options: SVCOptions = {}) {
		this.C = options.C ?? 1.0;
		this.kernel = options.kernel ?? 'rbf';
		this.degree = options.degree ?? 3;
		this.gamma = options.gamma ?? 'scale';
		this.coef0 = options.coef0 ?? 0.0;
		this.tol = options.tol ?? 1e-3;
		this.classWeight = options.classWeight ?? null;
		this.probability = options.probability ?? false;
		validateSVMOptions('svc', options);
	}

	/**
	 * Unique class labels in the order used by LIBSVM's multiclass decision functions.
	 *
	 * @returns A copy of the fitted model's class labels, or an empty array before fitting.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * console.log(classifier.classes_);
	 * ```
	 */
	get classes_(): readonly ClassificationLabel[] {
		return [...this.classes];
	}

	/**
	 * Dense support vectors, or null if the classifier is unfitted.
	 *
	 * @returns A matrix with shape `[nSupportVectors, nFeatures]`, or null.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * const vectors = classifier.supportVectors_;
	 * ```
	 */
	get supportVectors_(): NumericTensor | null {
		if (!this.modelState) return null;
		return svmStateMatrix(
			this.modelState.supportVectors,
			this.modelState.supportVectors.length / this.modelState.featureCount,
			this.modelState.featureCount
		);
	}

	/**
	 * LIBSVM dual coefficient matrix.
	 *
	 * @returns A matrix with shape `[nClasses - 1, nSupportVectors]`, or null.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * const coefficients = classifier.dualCoef_;
	 * ```
	 */
	get dualCoef_(): NumericTensor | null {
		if (!this.modelState) return null;
		return svmStateMatrix(
			this.modelState.dualCoefficients,
			this.modelState.coefficientShape[0],
			this.modelState.coefficientShape[1]
		);
	}

	/**
	 * Pairwise intercept values used by LIBSVM's one-vs-one decision functions.
	 *
	 * @returns An array of shape `[nClasses * (nClasses - 1) / 2]`, or null.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * const intercepts = classifier.intercept_;
	 * ```
	 */
	get intercept_(): NumericTensor | null {
		return this.modelState ? array(Array.from(this.modelState.rho, (value) => -value)) : null;
	}

	/**
	 * Number of support vectors for each class, in `classes_` order.
	 *
	 * @returns A copy of the per-class support vector counts.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * console.log(classifier.nSupport_);
	 * ```
	 */
	get nSupport_(): readonly number[] {
		return this.modelState ? Array.from(this.modelState.nSupport) : [];
	}

	/**
	 * Fit the SVM classifier according to given training data.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Class labels vector with length `nSamples`.
	 * @param options - Fit-time options. LIBSVM supports pre-aborted signals but not per-sample weights.
	 * @returns The fitted SVC instance.
	 * @throws {Error} If inputs are invalid, there are fewer than 2 classes, or WASM is not initialized.
	 * @example
	 * ```ts
	 * const { model } = await client.train(request).result;
	 * ```
	 
	 * @internal
*/
	fitInternal(
		X: MatrixLike,
		y: readonly ClassificationLabel[] | VectorLike,
		options?: FitOptions
	): this {
		const fitted = fitSVCEstimator(X, y, this.getParams() as SVCOptions, options);
		this.replaceState(fitted.handle, fitted.state);
		return this;
	}

	/**
	 * Evaluate one-vs-one decision functions for samples in `X`.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Pairwise decision values with shape `[nSamples, nClasses * (nClasses - 1) / 2]`.
	 * @throws {Error} If called before fitting or if feature dimensions do not match.
	 * @example
	 * ```ts
	 * const scores = classifier.decisionFunction([[0.25, 0.5]]);
	 * ```
	 */
	decisionFunction(X: MatrixLike): NumericTensor {
		const result = predictSVM(this.nativeHandle, this.modelState, X, false);
		return svmStateMatrix(
			result.decisions,
			result.predictions.length,
			this.modelState!.rho.length
		);
	}

	/**
	 * Return binary decision scores oriented toward the selected positive class.
	 * @param X - Input feature matrix.
	 * @param positiveLabel - Fitted class whose score should increase.
	 * @returns One oriented decision score per row.
	 * @throws {Error} If the model is not binary or the label is unknown.
	 * @example
	 * ```ts
	 * const scores = classifier.binaryDecisionScores([[0, 1]], 'yes');
	 * ```
	 * @internal
	 */
	binaryDecisionScores(X: MatrixLike, positiveLabel: ClassificationLabel): Float64Array {
		const state = this.modelState;
		if (!state || this.classes.length !== 2) throw new Error('Binary fitted SVC required.');
		const index = state.classLabels?.indexOf(positiveLabel) ?? -1;
		if (index < 0 || !this.classes.includes(positiveLabel))
			throw new Error('Unknown positive label.');
		const sign = state.modelLabels[0] === index ? 1 : -1;
		const result = predictSVM(this.nativeHandle, state, X, false);
		return Float64Array.from(result.decisions, (value) => sign * value);
	}

	/**
	 * Predict class labels for samples in `X`.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Predicted class labels.
	 * @throws {Error} If called before fitting or if feature dimensions do not match.
	 * @example
	 * ```ts
	 * const labels = classifier.predict([[0.25, 0.5]]);
	 * ```
	 */
	predict(X: MatrixLike): ClassificationLabel[] {
		if (this.decisionThreshold !== undefined)
			return thresholdedPrediction(this, this.predictProba(X))!;
		const result = predictSVM(this.nativeHandle, this.modelState, X);
		return Array.from(result.predictions, (encoded) => {
			const labelIndex = Math.trunc(encoded);
			const label = this.modelState!.classLabels![labelIndex];
			if (label === undefined) throw new Error('LIBSVM returned an unknown class label.');
			return label;
		});
	}

	/**
	 * Predict calibrated class probabilities.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Class probabilities with shape `[nSamples, nClasses]` in `classes_` order.
	 * @throws {Error} If probability training was disabled or the model is unfitted.
	 * @example
	 * ```ts
	 * const probabilities = classifier.predictProba([[0.25, 0.5]]);
	 * ```
	 */
	predictProba(X: MatrixLike): NumericTensor {
		if (!this.modelState || !this.probability || this.modelState.probabilityA.length === 0)
			throw new Error(
				'Probability estimates are unavailable; construct SVC with probability: true and fit it first.'
			);
		const result = predictSVM(this.nativeHandle, this.modelState, X, true);
		return svmStateMatrix(result.probabilities, result.predictions.length, this.classes.length);
	}

	/**
	 * Compute classification accuracy on test features and labels.
	 *
	 * @param X - Test samples.
	 * @param y - True class labels.
	 * @returns Mean accuracy score between 0.0 and 1.0.
	 * @throws {Error} If `X` and `y` have different or zero lengths.
	 * @example
	 * ```ts
	 * const accuracy = classifier.score([[0], [1]], ['left', 'right']);
	 * ```
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number {
		const predictions = this.predict(X);
		const trueLabels = extractSVMLabels(y);
		if (predictions.length !== trueLabels.length || trueLabels.length === 0)
			throw new Error('X and y must have the same non-zero number of samples.');
		let correct = 0;
		for (let index = 0; index < predictions.length; index += 1)
			if (predictions[index] === trueLabels[index]) correct += 1;
		return correct / trueLabels.length;
	}

	/**
	 * Return estimator hyperparameters.
	 *
	 * @returns The options used to configure this estimator.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * console.log(classifier.getParams());
	 * ```
	 */
	getParams(): Record<string, unknown> {
		return {
			C: this.C,
			kernel: this.kernel,
			degree: this.degree,
			gamma: this.gamma,
			coef0: this.coef0,
			tol: this.tol,
			classWeight: this.classWeight,
			probability: this.probability
		};
	}

	/**
	 * Export the fitted SVM state to JSON.
	 *
	 * @returns A JSON-compatible state with no realm-local native pointer.
	 * @throws {Error} If the classifier has not been fitted.
	 * @example
	 * ```ts
	 * const saved = classifier.toJSON();
	 * ```
	 */
	toJSON(): Record<string, unknown> {
		if (!this.modelState) throw new Error('Cannot serialize an unfitted SVC.');
		return { ...svmStateToJSON(this.modelState), ...decisionThresholdState(this) };
	}

	/**
	 * Reconstruct an SVC from a JSON-compatible state.
	 *
	 * @param state - State previously returned by `toJSON()`.
	 * @returns A fitted classifier with a native handle in this realm.
	 * @throws {Error} If state is malformed or LIBSVM WASM is not initialized.
	 * @example
	 * ```ts
	 * const copy = SVC.fromJSON(JSON.parse(JSON.stringify(classifier.toJSON())));
	 * ```
	 */
	static fromJSON(state: Record<string, unknown>): SVC {
		return SVC.fromModelState(state);
	}

	/**
	 * Reconstruct an SVC from transferable model state returned by `createTrainingClient`.
	 *
	 * @param state - Portable classifier model state.
	 * @returns A fitted classifier with a native handle in this realm.
	 * @throws {Error} If state is malformed or LIBSVM WASM is not initialized.
	 * @example
	 * ```ts
	 * const model = SVC.fromModelState(result.model);
	 * ```
	 */
	static fromModelState(state: SVMModelState | Record<string, unknown>): SVC {
		const fitted = restoreSVMState(state);
		if (fitted.state.kind !== 'svc') {
			disposeSVM(fitted.handle);
			throw new Error('SVR model state cannot be loaded as SVC.');
		}
		const model = new SVC(fitted.state.options as SVCOptions);
		model.replaceState(fitted.handle, fitted.state);
		restoreDecisionThreshold(model, state as Record<string, unknown>);
		return model;
	}

	/**
	 * Free the classifier's native LIBSVM allocations.
	 *
	 * @returns This estimator for chaining.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * classifier.dispose();
	 * ```
	 */
	dispose(): this {
		disposeSVM(this.nativeHandle);
		this.nativeHandle = undefined;
		this.modelState = undefined;
		this.classes = [];
		return this;
	}

	private replaceState(handle: number, state: SVMModelState): void {
		disposeSVM(this.nativeHandle);
		this.nativeHandle = handle;
		this.modelState = state;
		const encodedOrder = Array.from(state.modelLabels, (value) => Math.trunc(value));
		this.classes = encodedOrder.map((index) => state.classLabels![index]!);
	}
}
