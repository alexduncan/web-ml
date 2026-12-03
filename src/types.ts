/** Scalar values exposed by numeric tensors. Complex values use the common `{ re, im }` shape. */
export type NumericScalar = number | bigint | { readonly re: number; readonly im: number };

/** Typed storage exposed by a numeric tensor, including newer numeric and bigint typed arrays. */
export type NumericTypedArray = ArrayBufferView & ArrayLike<number | bigint>;

/**
 * Structural input contract for an existing numeric tensor.
 * Arrays from `numpy-ts` satisfy this contract without making that package part of web-ml's types.
 */
export interface NumericTensorInput {
	readonly shape: readonly number[];
	readonly ndim: number;
	readonly size: number;
	iget(flatIndex: number): NumericScalar;
}

/**
 * Numeric tensor returned by estimators and dimensionality-reduction helpers.
 * The compatibility release continues to return the current array objects; this interface keeps
 * the public declaration independent of the implementation package.
 */
export interface NumericTensor extends NumericTensorInput {
	readonly dtype: string;
	readonly data: NumericTypedArray;
	readonly strides: readonly number[];
	readonly flags: {
		readonly C_CONTIGUOUS: boolean;
		readonly F_CONTIGUOUS: boolean;
		readonly OWNDATA: boolean;
	};
	readonly base: NumericTensor | null;
	readonly itemsize: number;
	readonly nbytes: number;
	fill(value: number | bigint): void;
	[Symbol.iterator](): Iterator<NumericTensor | NumericScalar>;
	get(indices: number[]): NumericScalar;
	set(indices: number[], value: NumericScalar): void;
	iset(flatIndex: number, value: NumericScalar): void;
	copy(): NumericTensor;
	astype(dtype: string, copy?: boolean): NumericTensor;
	slice(...sliceStrings: string[]): NumericTensor;
	toString(): string;
	toArray(): unknown;
	tolist(): unknown;
	tobytes(): ArrayBuffer;
	dispose(): void;
	item(...indices: number[]): NumericScalar;
}

/** Numeric rows accepted from ordinary arrays and common typed arrays. */
export type NumericMatrixRow = readonly number[] | (ArrayBufferView & ArrayLike<number>);

/**
 * Permissible matrix-like inputs at API boundaries.
 * Can be a structural numeric tensor or standard nested JavaScript number arrays.
 */
export type MatrixLike = NumericTensorInput | readonly NumericMatrixRow[];

/**
 * Permissible vector-like inputs at API boundaries.
 * Can be a structural numeric tensor, a standard number array, or a typed array.
 */
export type VectorLike =
	NumericTensorInput | readonly number[] | (ArrayBufferView & ArrayLike<number>);

/**
 * Label types supported by classifiers.
 * Aligns with categorical targets (strings, integer class indices, or booleans).
 */
export type ClassificationLabel = string | number | boolean;

/** @internal Legacy fit context used only by estimator kernels inside compute workers. */
export interface FitOptions {
	/**
	 * Per-sample weights with shape `[nSamples]`.
	 * Emphasizes or de-emphasizes individual training samples during optimization.
	 */
	readonly sampleWeight?: VectorLike | null;

	/**
	 * Optional AbortSignal to cancel long-running iterative optimization.
	 */
	readonly signal?: AbortSignal;
}

/**
 * Base contract implemented by all estimators in web-ml.
 */
export interface BaseEstimator {
	/**
	 * Serializes fitted model state and hyperparameters to a plain JSON object.
	 *
	 * @returns Serialized JSON-compatible representation of the model.
	 */
	toJSON(): Record<string, unknown>;

	/**
	 * Returns the dictionary of hyperparameters configured for this estimator.
	 *
	 * @returns Dictionary of hyperparameters.
	 */
	getParams(): Record<string, unknown>;
}

/**
 * Supervised estimator for predicting continuous numerical target variables.
 */
export interface Regressor<TOptions extends object = object> extends BaseEstimator {
	/**
	 * Predict continuous values for feature matrix `X`.
	 *
	 * @param X - Input features matrix with shape `[nSamples, nFeatures]`.
	 * @returns Vector of predicted continuous values with shape `[nSamples]`.
	 */
	predict(X: MatrixLike): NumericTensor;

	/**
	 * Return the coefficient of determination $R^2$ of the prediction.
	 *
	 * $$ R^2 = 1 - \frac{\sum_{i=1}^n (y_i - \hat{y}_i)^2}{\sum_{i=1}^n (y_i - \bar{y})^2} $$
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True values for `X` with shape `[nSamples]`.
	 * @returns $R^2$ score of `this.predict(X)` with respect to `y`.
	 */
	score(X: MatrixLike, y: VectorLike): number;
}

/**
 * Supervised estimator for predicting discrete categorical class labels.
 */
export interface Classifier<TOptions extends object = object> extends BaseEstimator {
	/** Optional fitted binary probability cutoff selected by hyperparameter tuning. */
	decisionThreshold?: number;

	/** Positive class associated with `decisionThreshold`; defaults to `classes_[1]`. */
	decisionThresholdPositiveLabel?: ClassificationLabel;

	/**
	 * Distinct sorted class labels known to the classifier.
	 */
	readonly classes_: readonly ClassificationLabel[];

	/**
	 * Predict discrete class labels for feature matrix `X`.
	 *
	 * @param X - Input features matrix with shape `[nSamples, nFeatures]`.
	 * @returns Array of predicted class labels with length `nSamples`.
	 */
	predict(X: MatrixLike): ClassificationLabel[];

	/**
	 * Predict class probability estimates for feature matrix `X`.
	 *
	 * @param X - Input features matrix with shape `[nSamples, nFeatures]`.
	 * @returns 2D matrix of shape `[nSamples, nClasses]` containing class probabilities.
	 */
	predictProba?(X: MatrixLike): NumericTensor;

	/**
	 * Return the mean classification accuracy on the given test data and labels.
	 *
	 * $$ \text{Accuracy} = \frac{1}{n} \sum_{i=1}^n \mathbb{I}(y_i = \hat{y}_i) $$
	 *
	 * @param X - Test samples with shape `[nSamples, nFeatures]`.
	 * @param y - True class labels for `X`.
	 * @returns Mean accuracy fraction between 0.0 and 1.0.
	 */
	score(X: MatrixLike, y: readonly ClassificationLabel[] | VectorLike): number;
}

/**
 * Class balancing weights: `'balanced'` computes weights inversely proportional
 * to class frequencies, or an explicit record from label to weighting factor.
 *
 * A record must be a plain object or a null-prototype object (not an array, `Map` or class
 * instance). Each own enumerable key must equal `String(label)` for exactly one declared class
 * label and carry a positive finite weight; a key matching two labels (for example `'1'` for `1`
 * and `'1'`) is ambiguous and rejected. An unlisted class has weight `1`. Keys named
 * `constructor`, `toString` and `__proto__` are ordinary own labels. `LogisticRegression`,
 * `SVC` and `DecisionTreeClassifier` accept this option.
 *
 * @example
 * ```ts
 * const numeric: ClassWeight = { '10': 2, '2': 1 } // labels 10 and 2
 * const text: ClassWeight = { blue: 3 } // labels 'blue' and 'red'; 'red' keeps weight 1
 * const boolean: ClassWeight = { true: 1.5 } // labels false and true
 * ```
 */
export type ClassWeight = 'balanced' | Record<string | number, number> | null;

/**
 * Explicit Naive Bayes priors in observed portable label order, or a record keyed by
 * `String(label)`. Use one finite, non-negative value per observed class, with at
 * least one positive value. A record must be plain or have a null prototype, and
 * each own enumerable key must match exactly one class label. Use `null` for the
 * estimator's default.
 *
 * @example
 * ```ts
 * const positional: ClassPrior = [0.8, 0.2] // observed labels 2 and 10
 * const numeric: ClassPrior = { '2': 0.8, '10': 0.2 }
 * const boolean: ClassPrior = { false: 0, true: 1 }
 * ```
 */
export type ClassPrior = readonly number[] | Readonly<Record<string, number>> | null;
