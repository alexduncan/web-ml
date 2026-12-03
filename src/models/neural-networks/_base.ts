import { array } from 'numpy-ts/core';
import {
	add,
	divide,
	exp,
	greater,
	matmul,
	max,
	maximum,
	multiply,
	type NDArrayCore,
	negative,
	ones,
	reciprocal,
	sqrt,
	square,
	subtract,
	sum,
	tanh,
	transpose,
	where,
	zeros
} from 'numpy-ts/core';
import type { NumericTensor } from '../../types';

export type ActivationFunction = 'identity' | 'logistic' | 'tanh' | 'relu';
export type MlpSolver = 'sgd' | 'adam';

/**
 * Why MLP training ended: `'max-iter'` when the iteration budget was exhausted, `'tol'` when the
 * absolute change of the training objective fell to `tol` or below, and `'early-stopping'` when
 * the validation loss failed to improve for `nIterNoChange` consecutive epochs.
 */
export type MLPStopReason = 'max-iter' | 'tol' | 'early-stopping';

/**
 * Options for configuring a BaseMultilayerPerceptron.
 */
export interface BaseMultilayerPerceptronOptions {
	/**
	 * The ith element represents the number of neurons in the ith hidden layer.
	 */
	hiddenLayerSizes?: number | readonly number[];
	/**
	 * Activation function for the hidden layer.
	 */
	activation?: ActivationFunction;
	/** Optimizer. Default: `'adam'`. */
	solver?: MlpSolver;
	/**
	 * The initial learning rate used. Default: `0.001`.
	 */
	learningRate?: number;
	/**
	 * Stops training when the absolute change of the training objective between successive epochs
	 * is at most this value (0 disables this rule). With `earlyStopping`, also the minimum
	 * decrease of the validation loss that counts as an improvement. Default: `1e-6`.
	 */
	tol?: number;
	/**
	 * Maximum number of iterations. Default: `200`.
	 */
	maxIter?: number;
	/**
	 * Determines random number generation for weights and bias initialization.
	 */
	randomState?: number;
	/**
	 * Fraction of the fit rows held out to report a per-epoch validation loss, strictly between
	 * 0 and 1. Default: `null` (no validation split). The held-out rows are not trained on. Unless
	 * `earlyStopping` or `restoreBestWeights` applies, the fitted model keeps its final weights,
	 * and `tol` still monitors the training objective.
	 */
	validationFraction?: number | null;
	/**
	 * L2 penalty strength on weight matrices (never biases): adds
	 * `alpha / (2 * nTrain) * sum(||W||_F^2)` to the training objective, where `nTrain` is the
	 * number of rows trained on. Finite and at least 0. Default: `0` (no penalty).
	 */
	alpha?: number;
	/**
	 * Stops training when the validation loss has not improved by more than `tol` for
	 * `nIterNoChange` consecutive epochs. Requires `validationFraction`. Default: `false`.
	 *
	 * @example
	 * ```ts
	 * const options = {
	 *   algorithm: 'mlp-regressor',
	 *   options: { validationFraction: 0.2, earlyStopping: true, nIterNoChange: 5, tol: 0, alpha: 1e-4 }
	 * };
	 * ```
	 */
	earlyStopping?: boolean;
	/**
	 * Patience for `earlyStopping`: an integer of at least 1. Default: `10`. Ignored unless
	 * `earlyStopping` is `true`.
	 */
	nIterNoChange?: number;
	/**
	 * Restores the parameters of `bestEpoch_` when training ends. Requires `validationFraction`
	 * when `true`. Default: the effective `earlyStopping`.
	 */
	restoreBestWeights?: boolean;
}

/**
 * Public tensor type used for neural-network parameters and activations.
 */
export type Matrix = NumericTensor;

type OutputActivationFunction = 'identity' | 'logistic' | 'softmax';

/**
 * Base class for Multilayer Perceptron models.
 *
 * Implements the core forward and backward pass algorithms for neural networks.
 *
 * @example
 * // Used internally by MLPClassifier and MLPRegressor.
 */
export abstract class BaseMultilayerPerceptron {
	protected readonly hiddenLayerSizes: number[];
	protected readonly activation: ActivationFunction;
	protected readonly solver: MlpSolver;
	protected readonly learningRate: number;
	protected readonly tol: number;
	protected readonly maxIter: number;
	protected readonly randomState?: number;
	protected readonly validationFraction: number | null;
	protected readonly alpha: number;
	protected readonly earlyStopping: boolean;
	protected readonly nIterNoChange: number;
	protected readonly restoreBestWeights: boolean;

	coefs_: Matrix[] = [];
	intercepts_: Matrix[] = [];
	lossCurve_: number[] = [];
	/** Held-out loss per epoch aligned with `lossCurve_`, or `null` without `validationFraction`. */
	validationLossCurve_: number[] | null = null;
	nIter_ = 0;
	/** Why training ended; `null` before fit and for states saved before this field existed. */
	stopReason_: MLPStopReason | null = null;

	/**
	 * Index of the first minimum finite entry of `validationLossCurve_`, or `null` when there is
	 * no validation curve or none of its entries is finite. The fitted weights are those of this
	 * epoch only when best-weight restoration applies (`restoreBestWeights`).
	 *
	 * @returns The zero-based epoch index, or `null`.
	 * @throws Never.
	 * @example
	 * ```ts
	 * const epoch = model.bestEpoch_; // null unless validationFraction was set
	 * ```
	 */
	get bestEpoch_(): number | null {
		const curve = this.validationLossCurve_;
		if (!curve) return null;
		let best: number | null = null;
		for (let index = 0; index < curve.length; index += 1) {
			const value = curve[index]!;
			if (Number.isFinite(value) && (best === null || value < curve[best]!)) best = index;
		}
		return best;
	}

	protected abstract get outputActivation(): OutputActivationFunction;

	constructor(options: BaseMultilayerPerceptronOptions = {}) {
		this.hiddenLayerSizes = normaliseHiddenLayerSizes(options.hiddenLayerSizes ?? [100]);
		this.activation = options.activation ?? 'relu';
		this.solver = options.solver ?? 'adam';
		this.learningRate = options.learningRate ?? 0.001;
		this.tol = options.tol ?? 1e-6;
		this.maxIter = options.maxIter ?? 200;
		this.randomState = options.randomState;
		this.validationFraction = options.validationFraction ?? null;
		this.alpha = options.alpha ?? 0;
		this.earlyStopping = options.earlyStopping ?? false;
		this.nIterNoChange = options.nIterNoChange ?? 10;

		if (
			this.validationFraction !== null &&
			(typeof this.validationFraction !== 'number' ||
				!Number.isFinite(this.validationFraction) ||
				this.validationFraction <= 0 ||
				this.validationFraction >= 1)
		)
			throw new Error('validationFraction must be a finite number strictly between 0 and 1.');
		if (typeof this.alpha !== 'number' || !Number.isFinite(this.alpha) || this.alpha < 0)
			throw new Error('alpha must be a non-negative finite number.');
		if (typeof this.earlyStopping !== 'boolean')
			throw new Error('earlyStopping must be a boolean.');
		if (
			options.restoreBestWeights !== undefined &&
			typeof options.restoreBestWeights !== 'boolean'
		)
			throw new Error('restoreBestWeights must be a boolean.');
		this.restoreBestWeights = options.restoreBestWeights ?? this.earlyStopping;
		if (!Number.isInteger(this.nIterNoChange) || this.nIterNoChange < 1)
			throw new Error('nIterNoChange must be an integer of at least 1.');
		if (this.earlyStopping && this.validationFraction === null)
			throw new Error('earlyStopping requires validationFraction.');
		if (options.restoreBestWeights === true && this.validationFraction === null)
			throw new Error('restoreBestWeights requires validationFraction.');
		if (!Number.isFinite(this.learningRate) || this.learningRate <= 0) {
			throw new Error('learningRate must be a positive finite number.');
		}
		if (this.solver !== 'sgd' && this.solver !== 'adam')
			throw new Error(`Unsupported solver: ${String(this.solver)}.`);
		if (
			this.solver === 'adam' &&
			options.learningRate !== undefined &&
			options.learningRate !== 0.001
		)
			throw new Error('Adam uses the fixed learningRate 0.001.');
		if (!Number.isFinite(this.tol) || this.tol < 0)
			throw new Error('tol must be a non-negative finite number.');

		if (!Number.isInteger(this.maxIter) || this.maxIter < 1) {
			throw new Error('maxIter must be a positive integer.');
		}
		if (
			this.activation !== 'identity' &&
			this.activation !== 'logistic' &&
			this.activation !== 'tanh' &&
			this.activation !== 'relu'
		)
			throw new Error(`Unsupported activation: ${String(this.activation)}.`);
	}

	/**
	 * Fits the model to the training data matrix.
	 *
	 * @param X - The feature matrix with shape `[nSamples, nFeatures]`.
	 * @param y - The target matrix with shape `[nSamples, nOutputs]`.
	 * @returns The fitted model instance.
	 * @throws {Error} If the inputs are invalid.
	 */
	protected fitMatrix(X: Matrix, y: Matrix, validation?: { X: Matrix; y: Matrix }): this {
		const { nSamples, nFeatures } = validateFeatureMatrix(X);
		const { nOutputs } = validateTargetMatrix(y, nSamples);

		this.initialiseParameters(nFeatures, nOutputs);
		this.lossCurve_ = [];
		this.validationLossCurve_ = validation ? [] : null;
		this.nIter_ = 0;
		const moments =
			this.solver === 'adam'
				? this.coefs_.map((weights, index) => ({
						weightsFirst: zeros(Array.from(weights.shape)),
						weightsSecond: zeros(Array.from(weights.shape)),
						biasFirst: zeros(Array.from(this.intercepts_[index]!.shape)),
						biasSecond: zeros(Array.from(this.intercepts_[index]!.shape))
					}))
				: undefined;
		let previousLoss = Number.POSITIVE_INFINITY;
		this.stopReason_ = null;
		const restore = validation !== undefined && this.restoreBestWeights;
		const trackValidation = validation !== undefined && (this.earlyStopping || restore);
		let bestValidation = Number.POSITIVE_INFINITY;
		let noImprovement = 0;
		let snapshot: { coefs: Matrix[]; intercepts: Matrix[] } | null = null;
		let stopped = false;

		for (let iteration = 0; iteration < this.maxIter; iteration += 1) {
			const { activations, preActivations } = this.forwardPass(X);
			const output = last(activations);
			const dataLoss = this.loss(y, output);
			const currentLoss = this.alpha > 0 ? dataLoss + this.l2Penalty(nSamples) : dataLoss;
			this.lossCurve_.push(currentLoss);
			if (validation) {
				// Same pre-update parameters; the unpenalised data loss on the held-out rows.
				const validationOutput = last(this.forwardPass(validation.X).activations);
				const validationLoss = this.loss(validation.y, validationOutput);
				this.validationLossCurve_!.push(validationLoss);
				if (trackValidation) {
					const finite = Number.isFinite(validationLoss);
					if (this.earlyStopping) {
						if (finite && validationLoss < bestValidation - this.tol) noImprovement = 0;
						else noImprovement += 1;
					}
					if (finite && validationLoss < bestValidation) {
						bestValidation = validationLoss;
						// The updates replace array elements, so shallow copies of the outer arrays hold W_t.
						if (restore)
							snapshot = {
								coefs: [...this.coefs_],
								intercepts: [...this.intercepts_]
							};
					}
				}
			}

			const deltas = this.backpropagate(y, activations, preActivations);
			if (this.solver === 'adam')
				this.updateAdamParameters(activations, deltas, moments!, iteration + 1, nSamples);
			else this.updateParameters(activations, deltas, nSamples);
			this.nIter_ = iteration + 1;
			if (this.tol > 0 && Math.abs(previousLoss - currentLoss) <= this.tol) {
				this.stopReason_ = 'tol';
				stopped = true;
				break;
			}
			if (this.earlyStopping && noImprovement >= this.nIterNoChange) {
				this.stopReason_ = 'early-stopping';
				stopped = true;
				break;
			}
			previousLoss = currentLoss;
		}
		if (!stopped) this.stopReason_ = 'max-iter';
		if (snapshot) {
			this.coefs_ = [...snapshot.coefs];
			this.intercepts_ = [...snapshot.intercepts];
		}

		return this;
	}

	/**
	 * Predicts the output for the given feature matrix.
	 *
	 * @param X - The feature matrix with shape `[nSamples, nFeatures]`.
	 * @returns The predicted matrix.
	 * @throws {Error} If the model has not been fitted.
	 */
	protected predictMatrix(X: Matrix): Matrix {
		this.requireFitted();
		validateFeatureMatrix(X);
		return last(this.forwardPass(X).activations);
	}

	/**
	 * Hyperparameters configured for this estimator.
	 */
	getParams(): Record<string, unknown> {
		return {
			hiddenLayerSizes: this.hiddenLayerSizes,
			activation: this.activation,
			solver: this.solver,
			...(this.solver === 'sgd' ? { learningRate: this.learningRate } : {}),
			tol: this.tol,
			maxIter: this.maxIter,
			randomState: this.randomState,
			...(this.validationFraction !== null
				? { validationFraction: this.validationFraction }
				: {}),
			...(this.alpha !== 0 ? { alpha: this.alpha } : {}),
			...(this.earlyStopping
				? { earlyStopping: true, nIterNoChange: this.nIterNoChange }
				: {}),
			...(this.restoreBestWeights !== this.earlyStopping
				? { restoreBestWeights: this.restoreBestWeights }
				: {})
		};
	}

	/**
	 * Serializes fitted model state and hyperparameters to plain JSON.
	 */
	toJSON(): Record<string, unknown> {
		return {
			params: this.getParams(),
			coefs: this.coefs_.map((c) => Array.from(c.toArray() as number[])),
			intercepts: this.intercepts_.map((i) => Array.from(i.toArray() as number[])),
			lossCurve: this.lossCurve_,
			validationLossCurve: this.validationLossCurve_,
			nIter: this.nIter_,
			stopReason: this.stopReason_
		};
	}

	/**
	 * Gather the given rows of a row-array matrix into a new matrix, preserving index order.
	 *
	 * @param rows - Source rows.
	 * @param indices - Row indices to copy.
	 * @returns A new matrix with one row per index.
	 */
	protected gatherRows(rows: readonly (readonly number[])[], indices: Uint32Array): Matrix {
		return array(Array.from(indices, (index) => [...rows[index]!])) as Matrix;
	}

	protected abstract loss(yTrue: Matrix, yPred: Matrix): number;

	protected abstract outputDelta(yTrue: Matrix, yPred: Matrix): Matrix;

	private initialiseParameters(nFeatures: number, nOutputs: number): void {
		const layerSizes = [nFeatures, ...this.hiddenLayerSizes, nOutputs];
		const random = this.createRandomGenerator();

		this.coefs_ = [];
		this.intercepts_ = [];

		for (let layer = 0; layer < layerSizes.length - 1; layer += 1) {
			const fanIn = layerSizes[layer];
			const fanOut = layerSizes[layer + 1];

			if (fanIn === undefined || fanOut === undefined) {
				throw new Error('Invalid network layer configuration.');
			}

			const limit = Math.sqrt(6 / (fanIn + fanOut));
			this.coefs_.push(
				array(
					Array.from({ length: fanIn }, () =>
						Array.from({ length: fanOut }, () => (random() * 2 - 1) * limit)
					)
				)
			);
			this.intercepts_.push(zeros([fanOut]));
		}
	}

	private forwardPass(X: Matrix): {
		activations: Matrix[];
		preActivations: Matrix[];
	} {
		const activations: Matrix[] = [X];
		const preActivations: Matrix[] = [];

		for (let layer = 0; layer < this.coefs_.length; layer += 1) {
			const weights = this.coefs_[layer];
			const bias = this.intercepts_[layer];

			if (weights === undefined || bias === undefined) {
				throw new Error('Model parameters are not initialised.');
			}

			const previousActivation = last(activations);
			const linearOutput = add(
				matmul(previousActivation as NDArrayCore, weights as NDArrayCore) as NDArrayCore,
				bias as NDArrayCore
			) as NDArrayCore;
			const isOutputLayer = layer === this.coefs_.length - 1;
			const activationOutput = isOutputLayer
				? applyOutputActivation(linearOutput, this.outputActivation)
				: applyActivation(linearOutput, this.activation);

			preActivations.push(linearOutput);
			activations.push(activationOutput);
		}

		return { activations, preActivations };
	}

	private backpropagate(
		yTrue: Matrix,
		activations: Matrix[],
		preActivations: Matrix[]
	): Matrix[] {
		let currentDelta = this.outputDelta(yTrue, last(activations));
		const deltas: Matrix[] = [currentDelta];

		for (let layer = this.coefs_.length - 2; layer >= 0; layer -= 1) {
			const nextWeights = this.coefs_[layer + 1];
			const preActivation = preActivations[layer];
			const activationOutput = activations[layer + 1];

			if (
				nextWeights === undefined ||
				preActivation === undefined ||
				activationOutput === undefined
			) {
				throw new Error('Model parameters are not initialised.');
			}

			currentDelta = multiply(
				matmul(
					currentDelta as NDArrayCore,
					transpose(nextWeights as NDArrayCore) as NDArrayCore
				) as NDArrayCore,
				activationDerivative(
					preActivation,
					activationOutput,
					this.activation
				) as NDArrayCore
			) as NDArrayCore;
			deltas.unshift(currentDelta);
		}

		return deltas;
	}

	/** L2 penalty `alpha / (2 * nTrain) * sum(||W||_F^2)` over weight matrices only. */
	private l2Penalty(nTrain: number): number {
		let total = 0;
		for (const weights of this.coefs_) total += sum(square(weights as NDArrayCore)) as number;
		return (this.alpha / (2 * nTrain)) * total;
	}

	/** Adds the coupled L2 gradient `(alpha / nTrain) * W` to a weight gradient when `alpha > 0`. */
	private withWeightDecay(gradient: NDArrayCore, weights: Matrix, nTrain: number): NDArrayCore {
		if (this.alpha === 0) return gradient;
		return add(
			gradient,
			multiply(weights as NDArrayCore, this.alpha / nTrain) as NDArrayCore
		) as NDArrayCore;
	}

	private updateParameters(activations: Matrix[], deltas: Matrix[], nTrain: number): void {
		for (let layer = 0; layer < this.coefs_.length; layer += 1) {
			const weights = this.coefs_[layer];
			const bias = this.intercepts_[layer];
			const activation = activations[layer];
			const delta = deltas[layer];

			if (
				weights === undefined ||
				bias === undefined ||
				activation === undefined ||
				delta === undefined
			) {
				throw new Error('Model parameters are not initialised.');
			}

			const weightGradient = this.withWeightDecay(
				matmul(
					transpose(activation as NDArrayCore) as NDArrayCore,
					delta as NDArrayCore
				) as NDArrayCore,
				weights,
				nTrain
			);
			const biasGradient = sum(delta as NDArrayCore, 0) as NDArrayCore;

			const learningRate = array(this.learningRate);
			this.coefs_[layer] = subtract(
				weights as NDArrayCore,
				multiply(weightGradient, learningRate) as NDArrayCore
			) as NDArrayCore;
			this.intercepts_[layer] = subtract(
				bias as NDArrayCore,
				multiply(biasGradient, learningRate) as NDArrayCore
			) as NDArrayCore;
		}
	}

	private updateAdamParameters(
		activations: Matrix[],
		deltas: Matrix[],
		moments: {
			weightsFirst: NDArrayCore;
			weightsSecond: NDArrayCore;
			biasFirst: NDArrayCore;
			biasSecond: NDArrayCore;
		}[],
		step: number,
		nTrain: number
	): void {
		for (let layer = 0; layer < this.coefs_.length; layer += 1) {
			const weights = this.coefs_[layer];
			const bias = this.intercepts_[layer];
			const activation = activations[layer];
			const delta = deltas[layer];
			const state = moments[layer];
			if (!weights || !bias || !activation || !delta || !state)
				throw new Error('Model parameters are not initialised.');
			const weightGradient = this.withWeightDecay(
				matmul(
					transpose(activation as NDArrayCore) as NDArrayCore,
					delta as NDArrayCore
				) as NDArrayCore,
				weights,
				nTrain
			);
			const biasGradient = sum(delta as NDArrayCore, 0) as NDArrayCore;
			state.weightsFirst = add(
				multiply(state.weightsFirst, 0.9) as NDArrayCore,
				multiply(weightGradient, 0.1) as NDArrayCore
			) as NDArrayCore;
			state.weightsSecond = add(
				multiply(state.weightsSecond, 0.999) as NDArrayCore,
				multiply(square(weightGradient) as NDArrayCore, 0.001) as NDArrayCore
			) as NDArrayCore;
			state.biasFirst = add(
				multiply(state.biasFirst, 0.9) as NDArrayCore,
				multiply(biasGradient, 0.1) as NDArrayCore
			) as NDArrayCore;
			state.biasSecond = add(
				multiply(state.biasSecond, 0.999) as NDArrayCore,
				multiply(square(biasGradient) as NDArrayCore, 0.001) as NDArrayCore
			) as NDArrayCore;
			const weightUpdate = multiply(
				divide(state.weightsFirst, 1 - 0.9 ** step) as NDArrayCore,
				reciprocal(
					add(
						sqrt(
							divide(state.weightsSecond, 1 - 0.999 ** step) as NDArrayCore
						) as NDArrayCore,
						1e-8
					) as NDArrayCore
				) as NDArrayCore
			) as NDArrayCore;
			const biasUpdate = multiply(
				divide(state.biasFirst, 1 - 0.9 ** step) as NDArrayCore,
				reciprocal(
					add(
						sqrt(
							divide(state.biasSecond, 1 - 0.999 ** step) as NDArrayCore
						) as NDArrayCore,
						1e-8
					) as NDArrayCore
				) as NDArrayCore
			) as NDArrayCore;
			this.coefs_[layer] = subtract(
				weights as NDArrayCore,
				multiply(weightUpdate, 0.001) as NDArrayCore
			) as NDArrayCore;
			this.intercepts_[layer] = subtract(
				bias as NDArrayCore,
				multiply(biasUpdate, 0.001) as NDArrayCore
			) as NDArrayCore;
		}
	}

	private createRandomGenerator(): () => number {
		if (this.randomState === undefined) {
			return Math.random;
		}

		let state = Math.trunc(this.randomState) >>> 0;
		return () => {
			state = (1664525 * state + 1013904223) >>> 0;
			return state / 2 ** 32;
		};
	}

	private requireFitted(): void {
		if (this.coefs_.length === 0 || this.intercepts_.length === 0) {
			throw new Error(
				'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
			);
		}
	}
}

function normaliseHiddenLayerSizes(hiddenLayerSizes: number | readonly number[]): number[] {
	const sizes = Array.isArray(hiddenLayerSizes) ? [...hiddenLayerSizes] : [hiddenLayerSizes];

	if (sizes.length === 0) {
		throw new Error('hiddenLayerSizes must contain at least one layer.');
	}

	for (const size of sizes) {
		if (!Number.isInteger(size) || size < 1) {
			throw new Error('Every hidden layer size must be a positive integer.');
		}
	}

	return sizes;
}

function validateFeatureMatrix(X: Matrix): {
	nSamples: number;
	nFeatures: number;
} {
	const nSamples = X.shape[0];
	const nFeatures = X.shape[1];

	if (nSamples === undefined || nFeatures === undefined) {
		throw new Error('X must be a 2D array.');
	}

	if (nSamples === 0) {
		throw new Error('X must be a non-empty 2D array.');
	}

	if (nFeatures === 0) {
		throw new Error('X must contain at least one feature column.');
	}

	return { nSamples, nFeatures };
}

function validateTargetMatrix(
	y: Matrix,
	expectedSamples: number
): {
	nOutputs: number;
} {
	const nSamples = y.shape[0];
	const nOutputs = y.shape[1];

	if (nSamples !== expectedSamples) {
		throw new Error('y must contain one target row per sample in X.');
	}

	if (nOutputs === undefined || nOutputs === 0) {
		throw new Error('y must contain at least one output column.');
	}

	return { nOutputs };
}

function applyActivation(values: Matrix, activation: ActivationFunction): Matrix {
	switch (activation) {
		case 'identity':
			return values;
		case 'logistic':
			return reciprocal(
				add(
					exp(negative(values as NDArrayCore) as NDArrayCore) as NDArrayCore,
					1
				) as NDArrayCore
			) as NDArrayCore;
		case 'tanh':
			return tanh(values as NDArrayCore) as NDArrayCore;
		case 'relu':
			return maximum(values as NDArrayCore, 0) as NDArrayCore;
	}
}

function activationDerivative(
	preActivation: Matrix,
	activated: Matrix,
	activation: ActivationFunction
): Matrix {
	switch (activation) {
		case 'identity':
			return ones([...preActivation.shape]);
		case 'logistic':
			return multiply(
				activated as NDArrayCore,
				subtract(array(1), activated as NDArrayCore) as NDArrayCore
			) as NDArrayCore;
		case 'tanh':
			return subtract(
				array(1),
				multiply(activated as NDArrayCore, activated as NDArrayCore) as NDArrayCore
			) as NDArrayCore;
		case 'relu':
			return where(greater(preActivation as NDArrayCore, 0) as NDArrayCore, 1, 0) as Matrix;
	}
}

function applyOutputActivation(values: Matrix, activation: OutputActivationFunction): Matrix {
	if (activation === 'identity') {
		return values;
	}
	if (activation === 'logistic') {
		return reciprocal(
			add(
				exp(negative(values as NDArrayCore) as NDArrayCore) as NDArrayCore,
				1
			) as NDArrayCore
		) as NDArrayCore;
	}

	const maxValue = max(values as NDArrayCore, 1, true) as NDArrayCore;
	const exponents = exp(subtract(values as NDArrayCore, maxValue) as NDArrayCore) as NDArrayCore;
	const total = sum(exponents, 1, true) as NDArrayCore;
	return divide(exponents, total) as NDArrayCore;
}

function last<T>(values: readonly T[]): T {
	const value = values[values.length - 1];
	if (value === undefined) {
		throw new Error('Expected a non-empty array.');
	}

	return value;
}
