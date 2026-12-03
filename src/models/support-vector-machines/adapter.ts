import { array, reshape, variance, type NDArrayCore } from 'numpy-ts/core';
import type { NumericTensor } from '../../types';
import type { ClassificationLabel, FitOptions, MatrixLike, VectorLike } from '../../types';
import { assertClassWeight, ownClassWeight } from '../../training/class-label-options';
import type { SVCOptions, SVROptions, SVMKernel, SVMModelState } from './types';
import {
	assertSvmWasmInitialized,
	destroyNativeSvm,
	importNativeSvm,
	predictNativeSvm,
	trainNativeSvm
} from './libsvm-wasm';

export interface PreparedSVMData {
	readonly features: Float64Array;
	readonly targets: Float64Array;
	readonly rows: number;
	readonly columns: number;
}

export interface FittedSVMState {
	readonly handle: number;
	readonly state: SVMModelState;
}

/** Convert a matrix-like value into validated contiguous row-major float64 data. */
export function prepareSVMFeatures(input: MatrixLike): Omit<PreparedSVMData, 'targets'> {
	if (Array.isArray(input) && input.length === 0)
		throw new Error('X must be a non-empty 2D array.');
	if (Array.isArray(input)) {
		const width = Array.isArray(input[0]) ? input[0].length : -1;
		if (width < 0 || input.some((row) => !Array.isArray(row) || row.length !== width))
			throw new Error('X must be a rectangular numeric matrix.');
	}
	let matrix: NDArrayCore;
	try {
		matrix = isNDArray(input) ? input : array(input as number[][]);
	} catch {
		throw new Error('X must be a rectangular numeric matrix.');
	}
	if (matrix.ndim !== 2 || matrix.shape[0] === undefined || matrix.shape[1] === undefined)
		throw new Error('X must be a two-dimensional matrix.');
	const rows = matrix.shape[0];
	const columns = matrix.shape[1];
	if (rows < 1 || columns < 1) throw new Error('X must be a non-empty 2D array.');
	const features = new Float64Array(rows * columns);
	for (let row = 0; row < rows; row += 1) {
		for (let column = 0; column < columns; column += 1) {
			const value = Number(matrix.get([row, column]));
			if (!Number.isFinite(value)) throw new Error('X must not contain NaN or infinity.');
			features[row * columns + column] = value;
		}
	}
	return { features, rows, columns };
}

/** Convert one-dimensional array input to validated numeric labels or targets. */
export function prepareSVMVector(input: VectorLike): number[] {
	if (Array.isArray(input)) {
		if (!input.every((value) => typeof value === 'number'))
			throw new Error('y must contain numeric targets.');
		if (!input.every(Number.isFinite)) throw new Error('y must not contain NaN or infinity.');
		return [...input];
	}
	if (input instanceof Float64Array) {
		if (!input.every(Number.isFinite)) throw new Error('y must not contain NaN or infinity.');
		return Array.from(input);
	}
	if (isNDArray(input) && input.ndim === 1) {
		const values: number[] = [];
		for (let index = 0; index < input.size; index += 1) {
			const value = Number(input.iget(index));
			if (!Number.isFinite(value)) throw new Error('y must not contain NaN or infinity.');
			values.push(value);
		}
		return values;
	}
	throw new Error('y must be a one-dimensional numeric vector.');
}

/** Train from already packed data, as used by the estimator state adapter and worker tasks. */
export function fitSVMData(
	kind: 'svc' | 'svr',
	data: PreparedSVMData,
	options: SVCOptions | SVROptions = {},
	classLabels?: readonly ClassificationLabel[],
	progress?: {
		readonly isCancelled?: () => boolean;
		readonly report?: (
			update: import('../../training/worker-protocol').WorkerProgressUpdate
		) => void;
		readonly liveMetrics: boolean;
	}
): FittedSVMState {
	assertSvmWasmInitialized();
	validateSVMOptions(kind, options);
	if (data.features.length !== data.rows * data.columns)
		throw new Error('Feature data length does not match its declared shape.');
	if (data.targets.length !== data.rows)
		throw new Error('X and y must have the same number of samples.');
	for (const value of data.features)
		if (!Number.isFinite(value)) throw new Error('X must not contain NaN or infinity.');
	for (const value of data.targets)
		if (!Number.isFinite(value)) throw new Error('y must not contain NaN or infinity.');

	let labels = classLabels;
	let targets = data.targets;
	let weights: { label: number; weight: number }[] = [];
	if (kind === 'svc') {
		if (!labels || labels.length < 2)
			throw new Error('SVC requires at least two class labels.');
		if (!labels.every(isSVMLabel))
			throw new Error('classLabels must contain finite string, number, or boolean labels.');
		if (new Set(labels).size !== labels.length) throw new Error('classLabels must be unique.');
		for (const target of data.targets)
			if (!Number.isInteger(target) || target < 0 || target >= labels.length)
				throw new Error(
					`SVC targets must be integer class indices from 0 to ${labels.length - 1}.`
				);
		const observedCodes = Array.from(new Set(data.targets)).sort((left, right) => left - right);
		if (observedCodes.length < 2)
			throw new Error('SVC requires at least two observed classes.');
		assertClassWeight((options as SVCOptions).classWeight, labels);
		labels = observedCodes.map((code) => labels![code]!);
		targets = Float64Array.from(data.targets, (code) => observedCodes.indexOf(code));
		weights = classWeightOverrides(targets, labels, (options as SVCOptions).classWeight);
	}
	const resolvedGamma = resolveGamma(
		data.features,
		data.rows,
		data.columns,
		options.gamma ?? 'scale'
	);
	const native = trainNativeSvm(
		kind,
		data.features,
		targets,
		data.rows,
		data.columns,
		options,
		resolvedGamma,
		labels,
		weights,
		progress
			? {
					...progress,
					total: kind === 'svc' ? (labels!.length * (labels!.length - 1)) / 2 : 1
				}
			: undefined
	);
	return native;
}

/** Train from matrix/vector estimator arguments and preserve raw SVC labels. */
export function fitSVCEstimator(
	X: MatrixLike,
	y: readonly ClassificationLabel[] | VectorLike,
	options: SVCOptions,
	fitOptions?: FitOptions
): FittedSVMState {
	assertFitOptions(fitOptions);
	assertSvmWasmInitialized();
	const features = prepareSVMFeatures(X);
	const rawLabels = extractSVMLabels(y);
	if (rawLabels.length !== features.rows)
		throw new Error('X and y must have the same number of samples.');
	const classLabels = Array.from(new Set(rawLabels)).sort(compareLabels);
	if (classLabels.length < 2) throw new Error('SVC requires at least two distinct classes.');
	const targets = Float64Array.from(rawLabels, (label) => classLabels.indexOf(label));
	return fitSVMData('svc', { ...features, targets }, options, classLabels);
}

/** Train from matrix/vector estimator arguments for SVR. */
export function fitSVREstimator(
	X: MatrixLike,
	y: VectorLike,
	options: SVROptions,
	fitOptions?: FitOptions
): FittedSVMState {
	assertFitOptions(fitOptions);
	assertSvmWasmInitialized();
	const features = prepareSVMFeatures(X);
	const targets = prepareSVMVector(y);
	return fitSVMData('svr', { ...features, targets: Float64Array.from(targets) }, options);
}

/** Load typed or JSON model state into a native handle owned by this realm. */
export function restoreSVMState(value: SVMModelState | Record<string, unknown>): FittedSVMState {
	const state = normalizeSVMModelState(value);
	return { handle: importNativeSvm(state), state };
}

/** Export model state as JSON-compatible plain arrays. */
export function svmStateToJSON(state: SVMModelState): Record<string, unknown> {
	return {
		version: state.version,
		kind: state.kind,
		featureCount: state.featureCount,
		options: state.options,
		resolvedGamma: state.resolvedGamma,
		supportVectors: Array.from(state.supportVectors),
		dualCoefficients: Array.from(state.dualCoefficients),
		coefficientShape: [...state.coefficientShape],
		rho: Array.from(state.rho),
		modelLabels: Array.from(state.modelLabels),
		nSupport: Array.from(state.nSupport),
		probabilityA: Array.from(state.probabilityA),
		probabilityB: Array.from(state.probabilityB),
		...(state.classLabels ? { classLabels: [...state.classLabels] } : {})
	};
}

/** Return a numeric NDArray matrix copied from a packed row-major model buffer. */
export function svmStateMatrix(values: Float64Array, rows: number, columns: number): NumericTensor {
	if (values.length !== rows * columns)
		throw new Error('Packed SVM prediction values do not match the requested matrix shape.');
	return reshape(array(values), [rows, columns]) as NDArrayCore;
}

/** Run prediction after validating feature shape and values. */
export function predictSVM(
	handle: number | undefined,
	state: SVMModelState | undefined,
	X: MatrixLike,
	withProbabilities?: boolean
): ReturnType<typeof predictNativeSvm> {
	if (handle === undefined || !state)
		throw new Error(
			'Model has not been trained yet. Train with createTrainingClient().train(...) first.'
		);
	const features = prepareSVMFeatures(X);
	if (features.columns !== state.featureCount)
		throw new Error(
			`X has ${features.columns} features, but the model expects ${state.featureCount} features.`
		);
	return predictNativeSvm(
		handle,
		features.features,
		features.rows,
		features.columns,
		state.rho.length,
		state.classLabels?.length ?? 0,
		withProbabilities ??
			(state.kind === 'svc' && Boolean((state.options as SVCOptions).probability))
	);
}

/** Release a fitted state handle. */
export function disposeSVM(handle: number | undefined): void {
	destroyNativeSvm(handle);
}

function normalizeSVMModelState(value: SVMModelState | Record<string, unknown>): SVMModelState {
	const maybe = value as SVMModelState;
	if (maybe.version === 1 && maybe.supportVectors instanceof Float64Array) return maybe;
	const arrays = (key: string): Float64Array => {
		const item = (value as Record<string, unknown>)[key];
		if (item instanceof Float64Array) return item.slice();
		if (Array.isArray(item) && item.every((entry) => typeof entry === 'number'))
			return Float64Array.from(item as number[]);
		throw new Error(`Serialized SVM model has invalid ${key}.`);
	};
	const record = value as Record<string, unknown>;
	if (
		record.version !== 1 ||
		(record.kind !== 'svc' && record.kind !== 'svr') ||
		!Number.isInteger(record.featureCount) ||
		!Number.isFinite(record.resolvedGamma) ||
		!record.options ||
		typeof record.options !== 'object'
	)
		throw new Error('Serialized SVM model metadata is invalid.');
	const classLabels = Array.isArray(record.classLabels)
		? (record.classLabels as ClassificationLabel[])
		: undefined;
	const rawSupport = record.nSupport;
	if (!Array.isArray(rawSupport) && !(rawSupport instanceof Uint32Array))
		throw new Error('Serialized SVM model has invalid nSupport.');
	const shape = record.coefficientShape;
	if (!Array.isArray(shape) || shape.length !== 2)
		throw new Error('Serialized SVM model has invalid coefficientShape.');
	const state: SVMModelState = {
		version: 1,
		kind: record.kind,
		featureCount: record.featureCount as number,
		options: record.options as SVCOptions | SVROptions,
		resolvedGamma: record.resolvedGamma as number,
		supportVectors: arrays('supportVectors'),
		dualCoefficients: arrays('dualCoefficients'),
		coefficientShape: [Number(shape[0]), Number(shape[1])],
		rho: arrays('rho'),
		modelLabels: arrays('modelLabels'),
		nSupport:
			rawSupport instanceof Uint32Array
				? rawSupport.slice()
				: Uint32Array.from(rawSupport as number[]),
		probabilityA: arrays('probabilityA'),
		probabilityB: arrays('probabilityB'),
		...(classLabels ? { classLabels } : {})
	};
	if (state.kind === 'svc' && (!state.classLabels || state.classLabels.length < 2))
		throw new Error('Serialized SVC model has invalid classLabels.');
	return state;
}

export function extractSVMLabels(
	input: readonly ClassificationLabel[] | VectorLike
): ClassificationLabel[] {
	if (Array.isArray(input)) {
		const labels = [...input] as ClassificationLabel[];
		if (!labels.every(isSVMLabel))
			throw new Error('y must contain finite string, number, or boolean labels.');
		return labels;
	}
	if (input instanceof Float64Array) {
		const labels = Array.from(input);
		if (!labels.every(Number.isFinite)) throw new Error('y must not contain NaN or infinity.');
		return labels;
	}
	if (isNDArray(input) && input.ndim === 1) {
		const result: ClassificationLabel[] = [];
		for (let index = 0; index < input.size; index += 1) {
			const label = Number(input.iget(index));
			if (!Number.isFinite(label)) throw new Error('y must not contain NaN or infinity.');
			result.push(label);
		}
		return result;
	}
	throw new Error('y must be a one-dimensional label vector.');
}

function classWeightOverrides(
	targets: Float64Array,
	labels: readonly ClassificationLabel[],
	classWeight: SVCOptions['classWeight']
): { label: number; weight: number }[] {
	if (classWeight === undefined || classWeight === null) return [];
	const counts = new Uint32Array(labels.length);
	for (const target of targets) counts[target]! += 1;
	return labels.flatMap((label, index) => {
		const weight =
			classWeight === 'balanced'
				? targets.length / (labels.length * counts[index]!)
				: (ownClassWeight(classWeight, label) ?? 1);
		if (!Number.isFinite(weight) || weight <= 0)
			throw new Error(`Class weight for ${String(label)} must be a positive finite number.`);
		return weight === 1 ? [] : [{ label: index, weight }];
	});
}

function resolveGamma(
	features: Float64Array,
	rows: number,
	columns: number,
	gamma: number | 'scale' | 'auto'
): number {
	if (typeof gamma === 'number') {
		if (!Number.isFinite(gamma) || gamma < 0)
			throw new Error('gamma must be a non-negative finite number.');
		return gamma;
	}
	if (gamma === 'auto') return 1 / columns;
	const values = array(features);
	const result = variance(values);
	const totalVariance = typeof result === 'number' ? result : 1;
	if (!Number.isFinite(totalVariance))
		throw new Error('gamma scale could not be resolved from finite feature variance.');
	if (totalVariance <= 0) return 1 / columns;
	const resolved = 1 / columns / totalVariance;
	if (!Number.isFinite(resolved))
		throw new Error('gamma scale could not be resolved from feature variance.');
	return resolved;
}

/**
 * Validate public options before dispatching an SVM fit.
 *
 * @param kind - SVC or SVR formulation.
 * @param options - Requested estimator options.
 * @returns Nothing when all supplied values are supported and valid.
 * @throws {Error} If an option is invalid or unsupported by LIBSVM.
 * @example
 * ```ts
 * validateSVMOptions('svc', { C: 2, kernel: 'linear' });
 * ```
 */
export function validateSVMOptions(kind: 'svc' | 'svr', options: SVCOptions | SVROptions): void {
	const allowed = new Set([
		'C',
		'kernel',
		'degree',
		'gamma',
		'coef0',
		'tol',
		...(kind === 'svc' ? ['classWeight', 'probability'] : ['epsilon'])
	]);
	const unsupported = Object.keys(options).find((key) => !allowed.has(key));
	if (unsupported) throw new Error(`Option ${unsupported} is not supported by LIBSVM.`);
	const C = options.C ?? 1;
	const degree = options.degree ?? 3;
	const coef0 = options.coef0 ?? 0;
	const tol = options.tol ?? 1e-3;
	if (!Number.isFinite(C) || C <= 0) throw new Error('C must be a positive finite number.');
	if (!Number.isInteger(degree) || degree < 0)
		throw new Error('degree must be a non-negative integer.');
	if (!Number.isFinite(coef0)) throw new Error('coef0 must be finite.');
	if (!Number.isFinite(tol) || tol <= 0) throw new Error('tol must be a positive finite number.');
	if (!['linear', 'poly', 'rbf', 'sigmoid'].includes(options.kernel ?? 'rbf'))
		throw new Error('kernel is unsupported by LIBSVM.');
	if (typeof options.gamma === 'number' && (!Number.isFinite(options.gamma) || options.gamma < 0))
		throw new Error('gamma must be a non-negative finite number.');
	if (typeof options.gamma === 'string' && options.gamma !== 'scale' && options.gamma !== 'auto')
		throw new Error("gamma must be a number, 'scale', or 'auto'.");
	if (kind === 'svr') {
		const epsilon = (options as SVROptions).epsilon ?? 0.1;
		if (!Number.isFinite(epsilon) || epsilon < 0)
			throw new Error('epsilon must be a non-negative finite number.');
	}
	if (
		kind === 'svc' &&
		(options as SVCOptions).probability !== undefined &&
		typeof (options as SVCOptions).probability !== 'boolean'
	)
		throw new Error('probability must be boolean.');
	if (kind === 'svc') {
		assertClassWeight((options as SVCOptions).classWeight);
	}
}

function assertFitOptions(options?: FitOptions): void {
	if (options?.signal?.aborted) {
		const error = new Error('Training was aborted before LIBSVM started.');
		error.name = 'AbortError';
		throw error;
	}
	if (options?.sampleWeight != null)
		throw new Error(
			'Per-sample sampleWeight is not supported by LIBSVM. Use SVC classWeight for class balancing.'
		);
}

function compareLabels(left: ClassificationLabel, right: ClassificationLabel): number {
	if (typeof left === 'number' && typeof right === 'number') return left - right;
	return String(left).localeCompare(String(right));
}

function isSVMLabel(value: unknown): value is ClassificationLabel {
	return (
		typeof value === 'string' ||
		typeof value === 'boolean' ||
		(typeof value === 'number' && Number.isFinite(value))
	);
}

function isNDArray(value: unknown): value is NDArrayCore {
	return Boolean(
		value && typeof value === 'object' && 'shape' in value && 'ndim' in value && 'get' in value
	);
}
