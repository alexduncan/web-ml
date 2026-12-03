import {
	add,
	array,
	divide,
	linalg,
	matmul,
	maximum,
	mean,
	multiply,
	ones,
	sqrt,
	square,
	subtract,
	sum,
	transpose,
	type NDArrayCore
} from 'numpy-ts/core';
import type { NumericTensor } from '../../types';
import type { MatrixLike } from '../../types';
import { to2DArray } from '../../core/array-inputs';

/**
 * Result returned by a PCA request through `createTrainingClient().train(...)`.
 *
 * - components_         Principal axes in feature space.
 * - explained_variance_ Variance explained by each selected component.
 * - explained_variance_ratio_ Percentage of total variance explained by each component.
 * - singular_values_    Singular values corresponding to each selected component.
 * - mean_               Per-feature mean used to centre the data.
 * - transformed         Input data projected onto the selected principal components.
 */
export interface PCAResult {
	components_: NumericTensor;
	explained_variance_: NumericTensor;
	explained_variance_ratio_: NumericTensor;
	singular_values_: NumericTensor;
	mean_: NumericTensor;
	transformed: NumericTensor;
	standard_deviation_: NumericTensor;
}

/** Versioned, JSON-safe fitted PCA state. */
export interface PCAState {
	readonly version: 1;
	readonly options: PCAOptions;
	readonly components: readonly (readonly number[])[];
	readonly explainedVariance: readonly number[];
	readonly explainedVarianceRatio: readonly number[];
	readonly singularValues: readonly number[];
	readonly mean: readonly number[];
	readonly standardDeviation: readonly number[];
	readonly transformed?: readonly (readonly number[])[];
}

/**
 * Principal Component Analysis (PCA).
 * Options for configuring the algorithm.
 */
export interface PCAOptions {
	/**
	 * Number of principal components to keep.
	 *
	 * If omitted, all components are kept.
	 */
	nComponents?: number;

	/**
	 * Whether to centre each feature before PCA.
	 *
	 * defaults to true.
	 */
	center?: boolean;

	/**
	 * Whether to scale each feature to unit variance before PCA.
	 *
	 * defaults to false.
	 * If you want StandardScaler + PCA behaviour, set this to true.
	 */
	scale?: boolean;
}

/**
 * Fitted Principal Component Analysis transformer.
 *
 * Fit this model through `createTrainingClient().train({ algorithm: 'pca', ... })`.
 * The class exposes synchronous transformation, inverse transformation, and portable state.
 */
export class PCA {
	readonly nComponents?: number;
	readonly center: boolean;
	readonly scale: boolean;
	components_: NumericTensor | null = null;
	explained_variance_: NumericTensor | null = null;
	explained_variance_ratio_: NumericTensor | null = null;
	singular_values_: NumericTensor | null = null;
	mean_: NumericTensor | null = null;
	standard_deviation_: NumericTensor | null = null;
	transformed: NumericTensor | null = null;

	/**
	 * Create a PCA estimator configuration.
	 * @param options - Component count, centering, and scaling options.
	 * @returns An unfitted PCA estimator.
	 * @throws {Error} If the component count or preprocessing options are invalid.
	 * @example
	 * ```ts
	 * const pca = new PCA({ nComponents: 2, scale: true });
	 * ```
	 */
	constructor(options: PCAOptions = {}) {
		validatePCAOptions(options);
		this.nComponents = options.nComponents;
		this.center = options.center ?? true;
		this.scale = options.scale ?? false;
	}

	/**
	 * Project rows into the fitted principal-component basis.
	 * @param X - Matrix with the original fitted feature count.
	 * @returns Projected rows with shape `[sampleCount, nComponents]`.
	 * @throws {Error} If PCA is unfitted or the input shape/values are invalid.
	 * @example
	 * ```ts
	 * const scores = fittedPca.transform([[1, 2], [3, 4]]);
	 * ```
	 */
	transform(X: MatrixLike): NumericTensor {
		const { components, mean: meanVector, standardDeviation } = this.fittedState();
		const input = to2DArray(X);
		validateTransformInput(input, meanVector.size);
		let prepared = input;
		if (this.center) prepared = subtract(prepared, meanVector) as NDArrayCore;
		if (this.scale) prepared = divide(prepared, standardDeviation) as NDArrayCore;
		return matmul(prepared, transpose(components) as NDArrayCore) as NumericTensor;
	}

	/**
	 * Reconstruct feature-space rows from principal-component coordinates.
	 * @param X - Matrix with one column per retained component.
	 * @returns Reconstructed rows in the original feature space.
	 * @throws {Error} If PCA is unfitted or the input shape/values are invalid.
	 * @example
	 * ```ts
	 * const reconstructed = fittedPca.inverseTransform(scores);
	 * ```
	 */
	inverseTransform(X: MatrixLike): NumericTensor {
		const { components, mean: meanVector, standardDeviation } = this.fittedState();
		const input = to2DArray(X);
		validateTransformInput(input, components.shape[0] ?? 0);
		let reconstructed = matmul(input, components) as NDArrayCore;
		if (this.scale) reconstructed = multiply(reconstructed, standardDeviation) as NDArrayCore;
		if (this.center) reconstructed = add(reconstructed, meanVector) as NDArrayCore;
		return reconstructed as NumericTensor;
	}

	/**
	 * Return portable fitted state suitable for JSON serialization.
	 * @returns Versioned JSON-safe model state.
	 * @throws {Error} If PCA has not been fitted.
	 * @example
	 * ```ts
	 * const saved = JSON.stringify(fittedPca);
	 * ```
	 */
	toJSON(): PCAState {
		const { components, mean: meanVector, standardDeviation } = this.fittedState();
		return {
			version: 1,
			options: { nComponents: this.nComponents, center: this.center, scale: this.scale },
			components: nestedNumbers(components),
			explainedVariance: flatNumbers(this.explained_variance_!),
			explainedVarianceRatio: flatNumbers(this.explained_variance_ratio_!),
			singularValues: flatNumbers(this.singular_values_!),
			mean: flatNumbers(meanVector),
			standardDeviation: flatNumbers(standardDeviation)
		};
	}

	/**
	 * Restore and validate a fitted PCA state.
	 * @param state - JSON value previously returned by `toJSON()`.
	 * @returns A fitted PCA instance.
	 * @throws {Error} If the version, dimensions, options, or numeric values are invalid.
	 * @example
	 * ```ts
	 * const model = PCA.fromJSON(JSON.parse(saved));
	 * ```
	 */
	static fromJSON(state: unknown): PCA {
		if (!isRecord(state) || state.version !== 1 || !isRecord(state.options))
			throw new Error('Invalid PCA state: unsupported or missing version.');
		const options = state.options as PCAOptions;
		validatePCAOptions(options);
		const model = new PCA(options);
		const components = nestedFiniteNumbers(state.components, 'components');
		const meanValues = finiteNumbers(state.mean, 'mean');
		const stdValues = finiteNumbers(state.standardDeviation, 'standardDeviation');
		const variances = finiteNumbers(state.explainedVariance, 'explainedVariance');
		const ratios = finiteNumbers(state.explainedVarianceRatio, 'explainedVarianceRatio');
		const singular = finiteNumbers(state.singularValues, 'singularValues');
		const count = components.length;
		const features = meanValues.length;
		if (
			!features ||
			!count ||
			count > features ||
			components.some((row) => row.length !== features) ||
			stdValues.length !== features ||
			variances.length !== count ||
			ratios.length !== count ||
			singular.length !== count ||
			stdValues.some((value) => value <= 0) ||
			(options.nComponents !== undefined && options.nComponents !== count) ||
			variances.some((value) => value < 0) ||
			ratios.some((value) => value < 0 || value > 1) ||
			singular.some((value) => value < 0)
		)
			throw new Error('Invalid PCA state: fitted array dimensions are inconsistent.');
		model.components_ = array(components);
		model.mean_ = array(meanValues);
		model.standard_deviation_ = array(stdValues);
		model.explained_variance_ = array(variances);
		model.explained_variance_ratio_ = array(ratios);
		model.singular_values_ = array(singular);
		if (state.transformed !== undefined)
			model.transformed = array(nestedFiniteNumbers(state.transformed, 'transformed'));
		return model;
	}

	/** @internal Hydrate fitted fields from the worker's portable PCA result.
	 * @param options - Options used by the worker fit.
	 * @param result - Portable fitted fields copied into the page realm.
	 * @returns A fitted PCA instance.
	 * @throws This helper does not throw for a matching worker result.
	 * @example
	 * ```ts
	 * const model = PCA.fromTrainingResult(options, result);
	 * ```
	 */
	static fromTrainingResult(options: PCAOptions, result: PCAResult): PCA {
		const model = new PCA(options);
		model.components_ = result.components_ as NDArrayCore;
		model.explained_variance_ = result.explained_variance_ as NDArrayCore;
		model.explained_variance_ratio_ = result.explained_variance_ratio_ as NDArrayCore;
		model.singular_values_ = result.singular_values_ as NDArrayCore;
		model.mean_ = result.mean_ as NDArrayCore;
		model.standard_deviation_ = result.standard_deviation_ as NDArrayCore;
		model.transformed = result.transformed as NDArrayCore;
		return model;
	}

	private fittedState(): {
		components: NDArrayCore;
		mean: NDArrayCore;
		standardDeviation: NDArrayCore;
	} {
		if (!this.components_ || !this.mean_ || !this.standard_deviation_)
			throw new Error('PCA is not fitted. Train it through createTrainingClient().train().');
		return {
			components: this.components_ as NDArrayCore,
			mean: this.mean_ as NDArrayCore,
			standardDeviation: this.standard_deviation_ as NDArrayCore
		};
	}
}

/**
 * Performs Principal Component Analysis (PCA) on a 2D numeric dataset.
 *
 * PCA is a linear dimensionality reduction technique that computes the principal
 * components and uses them to perform a change of basis on the data.
 * Scaling requires centering. Non-finite values are rejected, and component signs are made
 * deterministic by choosing the orientation whose largest-magnitude loading is positive.
 *
 * The mathematical formulation involves eigenvalue decomposition of the covariance matrix:
 * $$ C = \frac{1}{n-1} \sum_{i=1}^{n} (x_i - \bar{x})(x_i - \bar{x})^T $$
 * $$ C \mathbf{v} = \lambda \mathbf{v} $$
 *
 * @param X - The input matrix with shape `[nSamples, nFeatures]`. Accepts either a standard 2D array or an NDArrayCore.
 * @param options - Configuration options for the PCA algorithm.
 * @returns An object containing the principal components, explained variance, and transformed data.
 * @throws {Error} If `X` is empty, not a 2D array, or contains non-finite values.
 * @throws {Error} If `nComponents` is invalid.
 *
 * @internal
 * @example
 * ```ts
 * import { createTrainingClient } from 'web-ml';
 * const run = createTrainingClient().train({
 *   algorithm: 'pca', options: { nComponents: 1 },
 *   data: { sampleCount: 3, featureCount: 2, targetCount: 0, batches: (async function* () {
 *     yield { rowCount: 3, features: new Float64Array([1, 2, 3, 4, 5, 6]) };
 *   })() }
 * });
 * const { model: result } = await run.result;
 * console.log(result.transformed);
 * ```
 */
export function principalComponentAnalysis(
	X: number[][] | NDArrayCore,
	options: PCAOptions = {}
): PCAResult {
	const { nComponents, center = true, scale = false } = options;

	const xMatrix = toNumpyTsArray(X);
	validateInputMatrix(xMatrix);

	const nSamples = xMatrix.shape[0] ?? 0;
	const nFeatures = xMatrix.shape[1] ?? 0;
	const maxComponents = Math.min(nSamples, nFeatures);
	const selectedComponents = nComponents ?? maxComponents;

	if (!Number.isInteger(selectedComponents) || selectedComponents < 1) {
		throw new Error('nComponents must be a positive integer.');
	}

	if (selectedComponents > maxComponents) {
		throw new Error(
			`nComponents must be <= min(nSamples, nFeatures). Received ${selectedComponents}, but maximum is ${maxComponents}.`
		);
	}
	if (scale && !center)
		throw new Error('PCA scaling requires centering; set center: true when scale: true.');

	const meanVector = mean(xMatrix, 0) as NDArrayCore;

	let stdVector: NDArrayCore;
	if (scale) {
		const diff = subtract(xMatrix, meanVector) as NDArrayCore;
		const variance = divide(
			sum(square(diff) as NDArrayCore, 0) as NDArrayCore,
			Math.max(1, nSamples - 1)
		) as NDArrayCore;
		stdVector = sqrt(variance) as NDArrayCore;

		// Avoid division by zero for constant columns
		// We can't easily do `where(stdVector === 0, 1, stdVector)` without boolean ops,
		// so we just read/write if necessary. Let's do a simple workaround:
		for (let i = 0; i < stdVector.size; i++) {
			if (Number(stdVector.iget(i)) === 0) {
				stdVector.iset(i, 1);
			}
		}
	} else {
		stdVector = ones([nFeatures], 'float64');
	}

	let XPrepared = xMatrix;
	if (center) {
		XPrepared = subtract(XPrepared, meanVector) as NDArrayCore;
	}
	if (scale) {
		XPrepared = divide(XPrepared, stdVector) as NDArrayCore;
	}

	const covarianceMatrix = divide(
		matmul(transpose(XPrepared) as NDArrayCore, XPrepared) as NDArrayCore,
		Math.max(1, nSamples - 1)
	) as NDArrayCore;

	const eigenDecomp = linalg.eigh(covarianceMatrix) as {
		w: NDArrayCore;
		v: NDArrayCore;
	};
	const eigenvalues = eigenDecomp.w;
	const eigenvectors = eigenDecomp.v;

	// numpy's eigh returns eigenvalues in ascending order.
	// We need them in descending order.
	const nEigen = eigenvalues.size;
	const sortedIndices = [];
	for (let i = 0; i < nEigen; i++) {
		sortedIndices.push({ value: Number(eigenvalues.iget(i)), index: i });
	}
	sortedIndices.sort((a, b) => b.value - a.value);

	const selectedIndices = sortedIndices.slice(0, selectedComponents);
	const explainedVarianceArray = selectedIndices.map((item) => Math.max(0, item.value));

	// Reconstruct components_ matrix (shape: [n_components, n_features])
	// eigenvectors is shape [n_features, n_features] where columns are eigenvectors
	const componentsData = [];
	for (let i = 0; i < selectedComponents; i++) {
		const colIndex = selectedIndices[i]?.index ?? 0;
		const rowData = [];
		let pivotRow = 0;
		let pivotMagnitude = -1;
		for (let row = 0; row < nFeatures; row++) {
			// eigh eigenvectors are in columns, so we read row `row` and col `colIndex`
			// Assuming contiguous 2D array: offset = row * nFeatures + colIndex
			const value = Number(eigenvectors.iget(row * nFeatures + colIndex));
			rowData.push(value);
			if (Math.abs(value) > pivotMagnitude) {
				pivotMagnitude = Math.abs(value);
				pivotRow = row;
			}
		}
		componentsData.push(rowData[pivotRow]! < 0 ? rowData.map((value) => -value) : rowData);
	}
	const components_ = array(componentsData);

	const explained_variance_ = array(explainedVarianceArray);
	const totalVariance = sortedIndices.reduce((total, item) => total + Math.max(0, item.value), 0);
	const ratios = explainedVarianceArray.map((value) =>
		totalVariance === 0 ? 0 : value / totalVariance
	);
	const ratioTotal = ratios.reduce((total, value) => total + value, 0);
	const explained_variance_ratio_ = array(
		ratioTotal > 1 ? ratios.map((value) => value / ratioTotal) : ratios
	);

	const singular_values_ = sqrt(
		multiply(maximum(explained_variance_, 0) as NDArrayCore, array(nSamples - 1)) as NDArrayCore
	) as NDArrayCore;

	const transformed = matmul(XPrepared, transpose(components_) as NDArrayCore) as NDArrayCore;

	return {
		components_,
		explained_variance_,
		explained_variance_ratio_,
		singular_values_,
		mean_: center ? meanVector : array(new Array(nFeatures).fill(0)),
		transformed,
		standard_deviation_: stdVector
	};
}

/** @internal Validate a public transform matrix after backend conversion.
 * @param X - Backend matrix input.
 * @param expectedColumns - Required input width.
 * @returns Nothing when the shape and values are valid.
 * @throws {Error} If the matrix is empty, mismatched, or non-finite.
 * @example
 * ```ts
 * validateTransformInput(matrix, 4);
 * ```
 */
function validateTransformInput(X: NDArrayCore, expectedColumns: number): void {
	if (X.ndim !== 2 || X.shape[0] === 0 || X.shape[1] !== expectedColumns)
		throw new Error(`X must be a non-empty 2D matrix with ${expectedColumns} columns.`);
	for (let index = 0; index < X.size; index++)
		if (!Number.isFinite(Number(X.iget(index))))
			throw new Error('X must contain only finite values.');
}

/** @internal Validate PCA options restored from portable state.
 * @param options - Options to validate.
 * @returns Nothing when all provided options are supported.
 * @throws {Error} If an option is malformed or unsupported.
 * @example
 * ```ts
 * validatePCAOptions({ nComponents: 2, scale: true });
 * ```
 */
function validatePCAOptions(options: PCAOptions): void {
	for (const key of Object.keys(options))
		if (key !== 'nComponents' && key !== 'center' && key !== 'scale')
			throw new Error(`Unsupported PCA option: ${key}.`);
	if (
		options.nComponents !== undefined &&
		(!Number.isInteger(options.nComponents) || options.nComponents < 1)
	)
		throw new Error('nComponents must be a positive integer.');
	if (options.center !== undefined && typeof options.center !== 'boolean')
		throw new Error('center must be boolean.');
	if (options.scale !== undefined && typeof options.scale !== 'boolean')
		throw new Error('scale must be boolean.');
	if (options.scale && options.center === false)
		throw new Error('PCA scaling requires centering; set center: true when scale: true.');
}

/** @internal Check whether an untrusted value is a plain object record.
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

/** @internal Convert a JSON array into finite numeric state.
 * @param value - Untrusted array-like state.
 * @param name - State field name for diagnostics.
 * @returns A copied numeric array.
 * @throws {Error} If the value is not an array of finite numbers.
 * @example
 * ```ts
 * const values = finiteNumbers([1, 2], 'mean');
 * ```
 */
function finiteNumbers(value: unknown, name: string): number[] {
	if (
		!Array.isArray(value) ||
		!value.every((item) => typeof item === 'number' && Number.isFinite(item))
	)
		throw new Error(`Invalid PCA state: ${name} must contain finite numbers.`);
	return [...value] as number[];
}

/** @internal Convert nested JSON arrays into finite numeric matrix state.
 * @param value - Untrusted matrix state.
 * @param name - State field name for diagnostics.
 * @returns A copied numeric matrix.
 * @throws {Error} If any row is not an array of finite numbers.
 * @example
 * ```ts
 * const rows = nestedFiniteNumbers([[1, 2]], 'components');
 * ```
 */
function nestedFiniteNumbers(value: unknown, name: string): number[][] {
	if (!Array.isArray(value)) throw new Error(`Invalid PCA state: ${name} must be a matrix.`);
	return value.map((row) => finiteNumbers(row, name));
}

/** @internal Copy a structural tensor into JSON-safe values.
 * @param value - Tensor to copy.
 * @returns Numeric values in storage order.
 * @throws This helper can throw only if the tensor's indexed read fails.
 * @example
 * ```ts
 * const values = flatNumbers(tensor);
 * ```
 */
function flatNumbers(value: NumericTensor): number[] {
	return Array.from({ length: value.size }, (_, index) => Number(value.iget(index)));
}

/** @internal Copy a rank-two structural tensor into nested JSON-safe values.
 * @param value - Two-dimensional tensor to copy.
 * @returns Numeric rows in storage order.
 * @throws This helper can throw only if the tensor's indexed read fails.
 * @example
 * ```ts
 * const rows = nestedNumbers(matrix);
 * ```
 */
function nestedNumbers(value: NumericTensor): number[][] {
	const rows = value.shape[0] ?? 0;
	const columns = value.shape[1] ?? 0;
	const values = flatNumbers(value);
	return Array.from({ length: rows }, (_, row) =>
		values.slice(row * columns, (row + 1) * columns)
	);
}

/**
 * Validates that the input matrix is a valid 2D array or NDArrayCore with at least two samples.
 *
 * @param X - The input data to validate.
 * @throws {Error} If the matrix dimensions are missing, empty, or too small for PCA.
 */
function validateInputMatrix(X: NDArrayCore): void {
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

	if (nSamples < 2) {
		throw new Error('PCA requires at least two samples.');
	}
	for (let index = 0; index < X.size; index += 1)
		if (!Number.isFinite(Number(X.iget(index))))
			throw new Error('X must contain only finite values.');
}

/** @internal
 *
 * Helper to ensure the input data is converted to an NDArrayCore.
 *
 * @param X - The raw input data, which can be standard nested arrays or an existing NDArrayCore.
 * @returns The converted or original NDArrayCore.
 */
export function toNumpyTsArray(X: number[][] | NDArrayCore): NDArrayCore {
	if ('shape' in X) {
		return X as NDArrayCore;
	}
	return array(X);
}
