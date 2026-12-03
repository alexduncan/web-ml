import { array, type NDArrayCore } from 'numpy-ts/core';
import type { FitOptions, MatrixLike, NumericTensor, Regressor, VectorLike } from '../../types';
import { r2Score } from '../../metrics/regression';
import type { SVROptions, SVMKernel, SVMModelState } from './types';
import {
	disposeSVM,
	fitSVREstimator,
	prepareSVMVector,
	predictSVM,
	restoreSVMState,
	validateSVMOptions,
	svmStateMatrix,
	svmStateToJSON
} from './adapter';

/**
 * Support Vector Regressor (SVR) based on LIBSVM.
 *
 * Epsilon-Support Vector Regression finds a function $f(x)$ that deviates from
 * true values $y_i$ by at most $\varepsilon$, while remaining as flat as possible.
 *
 * Optimization formulation with $\varepsilon$-insensitive loss:
 * $$ L_\varepsilon(y, f(x)) = \max(0, |y - f(x)| - \varepsilon) $$
 *
 * Primal objective:
 * $$ \min_{w, b, \xi, \xi^*} \frac{1}{2} \|w\|_2^2 + C \sum_{i=1}^n (\xi_i + \xi_i^*) $$
 * $$ \text{s.t.} \quad y_i - f(x_i) \le \varepsilon + \xi_i, \quad f(x_i) - y_i \le \varepsilon + \xi_i^*, \quad \xi_i, \xi_i^* \ge 0 $$
 *
 * Dual prediction equation:
 * $$ f(x) = \sum_{i=1}^n (\alpha_i - \alpha_i^*) K(x_i, x) + b $$
 *
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 * const X = [[1], [2], [3], [4], [5]];
 * const y = [1.2, 1.9, 3.2, 3.8, 5.1];
 *
 * const run = createTrainingClient().train({
 *   algorithm: 'support-vector-regressor', options: { kernel: 'rbf', C: 1.0, epsilon: 0.1 },
 *   data: { sampleCount: 5, featureCount: 1, targetCount: 1, batches: (async function* () {
 *     yield { rowCount: 5, features: new Float64Array([1, 2, 3, 4, 5]), targets: new Float64Array([1.2, 1.9, 3.2, 3.8, 5.1]) };
 *   })() }
 * });
 * const { model } = await run.result;
 *
 * const predictions = model.predict([[2.5], [4.5]]);
 * console.log('R^2 Score:', model.score(X, y));
 * model.dispose();
 * ```
 */
export class SVR implements Regressor<SVROptions> {
	readonly C: number;
	readonly epsilon: number;
	readonly kernel: SVMKernel;
	readonly degree: number;
	readonly gamma: SVROptions['gamma'];
	readonly coef0: number;
	readonly tol: number;

	private nativeHandle?: number;
	private modelState?: SVMModelState;

	/**
	 * Construct an SVR estimator.
	 *
	 * @param options - Hyperparameters supported by LIBSVM epsilon-SVR.
	 * @returns A new untrained regressor.
	 * @throws {Error} If hyperparameters are outside their valid ranges.
	 * @example
	 * ```ts
	 * const regressor = new SVR({ kernel: 'linear', epsilon: 0.05 });
	 * ```
	 */
	constructor(options: SVROptions = {}) {
		this.C = options.C ?? 1.0;
		this.epsilon = options.epsilon ?? 0.1;
		this.kernel = options.kernel ?? 'rbf';
		this.degree = options.degree ?? 3;
		this.gamma = options.gamma ?? 'scale';
		this.coef0 = options.coef0 ?? 0.0;
		this.tol = options.tol ?? 1e-3;
		validateSVMOptions('svr', options);
	}

	/**
	 * Array of support vectors, or null if unfitted.
	 *
	 * @returns A matrix with shape `[nSupportVectors, nFeatures]`, or null.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * const vectors = regressor.supportVectors_;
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
	 * Dual coefficients ($\alpha_i - \alpha_i^*$) of support vectors.
	 *
	 * @returns A vector with length `nSupportVectors`, or null.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * const coefficients = regressor.dualCoef_;
	 * ```
	 */
	get dualCoef_(): NumericTensor | null {
		return this.modelState ? array(Array.from(this.modelState.dualCoefficients)) : null;
	}

	/**
	 * Intercept / bias scalar in the decision function.
	 *
	 * @returns The fitted intercept, or null before fitting.
	 * @throws This getter does not throw.
	 * @example
	 * ```ts
	 * console.log(regressor.intercept_);
	 * ```
	 */
	get intercept_(): number | null {
		return this.modelState ? -(this.modelState.rho[0] ?? 0) : null;
	}

	/**
	 * Fit the SVR model according to the given training data.
	 *
	 * @param X - Feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - Target vector with shape `[nSamples]`.
	 * @param options - Fit-time options. LIBSVM supports pre-aborted signals but not per-sample weights.
	 * @returns The fitted SVR instance for chaining.
	 * @throws {Error} If `X` or `y` are empty or incompatible, or WASM is not initialized.
	 * @example
	 * ```ts
	 * const { model } = await client.train(request).result;
	 * ```
	 
	 * @internal
*/
	fitInternal(X: MatrixLike, y: VectorLike, options?: FitOptions): this {
		const fitted = fitSVREstimator(X, y, this.getParams() as SVROptions, options);
		this.replaceState(fitted.handle, fitted.state);
		return this;
	}

	/**
	 * Predict continuous values for feature matrix `X`.
	 *
	 * @param X - Input feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns Vector of continuous predicted targets.
	 * @throws {Error} If called before fitting or if feature dimensions do not match.
	 * @example
	 * ```ts
	 * const predictions = regressor.predict([[2.5], [4.5]]);
	 * ```
	 */
	predict(X: MatrixLike): NumericTensor {
		const result = predictSVM(this.nativeHandle, this.modelState, X);
		return array(Array.from(result.predictions));
	}

	/**
	 * Return the coefficient of determination $R^2$ on test data.
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True values for `X` with shape `[nSamples]`.
	 * @returns The $R^2$ score.
	 * @throws {Error} If `X` and `y` have different or zero lengths.
	 * @example
	 * ```ts
	 * const score = regressor.score([[0], [1]], [1, 3]);
	 * ```
	 */
	score(X: MatrixLike, y: VectorLike): number {
		const predictions = this.predict(X);
		const predictionValues = Array.from({ length: predictions.size }, (_, index) =>
			Number(predictions.iget(index))
		);
		return r2Score(prepareSVMVector(y), predictionValues);
	}

	/**
	 * Return estimator hyperparameters.
	 *
	 * @returns The options used to configure this estimator.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * console.log(regressor.getParams());
	 * ```
	 */
	getParams(): Record<string, unknown> {
		return {
			C: this.C,
			epsilon: this.epsilon,
			kernel: this.kernel,
			degree: this.degree,
			gamma: this.gamma,
			coef0: this.coef0,
			tol: this.tol
		};
	}

	/**
	 * Export the fitted SVM state to JSON.
	 *
	 * @returns A JSON-compatible state with no realm-local native pointer.
	 * @throws {Error} If the regressor has not been fitted.
	 * @example
	 * ```ts
	 * const saved = regressor.toJSON();
	 * ```
	 */
	toJSON(): Record<string, unknown> {
		if (!this.modelState) throw new Error('Cannot serialize an unfitted SVR.');
		return svmStateToJSON(this.modelState);
	}

	/**
	 * Reconstruct an SVR from a JSON-compatible state.
	 *
	 * @param state - State previously returned by `toJSON()`.
	 * @returns A fitted regressor with a native handle in this realm.
	 * @throws {Error} If state is malformed or LIBSVM WASM is not initialized.
	 * @example
	 * ```ts
	 * const copy = SVR.fromJSON(JSON.parse(JSON.stringify(regressor.toJSON())));
	 * ```
	 */
	static fromJSON(state: Record<string, unknown>): SVR {
		return SVR.fromModelState(state);
	}

	/**
	 * Reconstruct an SVR from transferable model state returned by `createTrainingClient`.
	 *
	 * @param state - Portable regressor model state.
	 * @returns A fitted regressor with a native handle in this realm.
	 * @throws {Error} If state is malformed or LIBSVM WASM is not initialized.
	 * @example
	 * ```ts
	 * const model = SVR.fromModelState(result.model);
	 * ```
	 */
	static fromModelState(state: SVMModelState | Record<string, unknown>): SVR {
		const fitted = restoreSVMState(state);
		if (fitted.state.kind !== 'svr') {
			disposeSVM(fitted.handle);
			throw new Error('SVC model state cannot be loaded as SVR.');
		}
		const model = new SVR(fitted.state.options as SVROptions);
		model.replaceState(fitted.handle, fitted.state);
		return model;
	}

	/**
	 * Free the regressor's native LIBSVM allocations.
	 *
	 * @returns This estimator for chaining.
	 * @throws This method does not throw.
	 * @example
	 * ```ts
	 * regressor.dispose();
	 * ```
	 */
	dispose(): this {
		disposeSVM(this.nativeHandle);
		this.nativeHandle = undefined;
		this.modelState = undefined;
		return this;
	}

	private replaceState(handle: number, state: SVMModelState): void {
		disposeSVM(this.nativeHandle);
		this.nativeHandle = handle;
		this.modelState = state;
	}
}
