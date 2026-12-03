import type { WorkerTask } from '../../training/worker-protocol';
import { LINEAR_REGRESSION_WASM_ARTIFACT } from '../../training/model-backends';

const LINEAR_REGRESSION_WASM_ABI = 2;

interface LinearRegressionWasmExports {
	readonly memory: WebAssembly.Memory;
	abi_version(): number;
	linear_ols_statistics(
		features: number,
		targets: number,
		rows: number,
		columns: number,
		output: number
	): void;
	linear_ols_solve(
		statistics: number,
		rows: number,
		columns: number,
		fitIntercept: number,
		regularization: number,
		unregularized: number,
		unregularizedCount: number,
		scratch: number,
		output: number
	): number;
	linear_qr_partial(
		features: number,
		targets: number,
		rows: number,
		columns: number,
		fitIntercept: number,
		scratch: number,
		output: number
	): void;
	linear_qr_solve(
		partials: number,
		partialCount: number,
		rows: number,
		columns: number,
		fitIntercept: number,
		regularization: number,
		unregularized: number,
		unregularizedCount: number,
		rankTolerance: number,
		scratch: number,
		permutation: number,
		output: number
	): number;
	linear_optimizer_update(
		state: number,
		partials: number,
		partialCount: number,
		parameterCount: number,
		lossDivisor: number,
		learningRate: number,
		l1Rate: number,
		l2Rate: number,
		unregularized: number,
		unregularizedCount: number,
		output: number
	): number;
	linear_gradient(
		features: number,
		targets: number,
		weights: number,
		rows: number,
		columns: number,
		totalRows: number,
		bias: number,
		output: number
	): void;
	linear_predict(
		features: number,
		weights: number,
		rows: number,
		columns: number,
		bias: number,
		output: number
	): void;
}

let wasmExports: LinearRegressionWasmExports | undefined;
let modulePromise: Promise<LinearRegressionWasmExports> | undefined;

/**
 * Initialize the per-realm LinearRegression WASM module.
 *
 * @param url - URL of the versioned model module beside the package worker artifacts.
 * @returns A promise that resolves when the module exports and ABI are validated.
 * @throws {Error} If the module cannot load or its ABI version is incompatible.
 * @example
 * ```ts
 * await initializeLinearRegressionWasm();
 * ```
 * @internal
 */
export async function initializeLinearRegressionWasm(
	url: URL = new URL(`./wasm/${LINEAR_REGRESSION_WASM_ARTIFACT}`, import.meta.url)
): Promise<void> {
	if (wasmExports) return;
	if (!modulePromise) {
		const pending = fetch(url).then(async (response) => {
			if (!response.ok)
				throw new Error(`Unable to load LinearRegression WASM: ${response.status}.`);
			const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
			const exports = instance.exports as unknown as LinearRegressionWasmExports;
			if (
				!(exports.memory instanceof WebAssembly.Memory) ||
				typeof exports.abi_version !== 'function' ||
				exports.abi_version() !== LINEAR_REGRESSION_WASM_ABI
			)
				throw new Error('The LinearRegression WASM module has an incompatible ABI.');
			for (const name of [
				'linear_ols_statistics',
				'linear_ols_solve',
				'linear_qr_partial',
				'linear_qr_solve',
				'linear_optimizer_update',
				'linear_gradient',
				'linear_predict'
			]) {
				if (typeof exports[name as keyof LinearRegressionWasmExports] !== 'function')
					throw new Error(`The LinearRegression WASM module is missing ${name}.`);
			}
			wasmExports = exports;
			return exports;
		});
		modulePromise = pending;
		void pending.catch(() => {
			if (modulePromise === pending) modulePromise = undefined;
		});
	}
	await modulePromise;
}

/**
 * Read the current linear-memory allocation of the initialized model module.
 *
 * @returns The WASM memory size in bytes, or `undefined` before initialization.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const bytes = linearRegressionWasmMemoryBytes();
 * ```
 * @internal
 */
export function linearRegressionWasmMemoryBytes(): number | undefined {
	return wasmExports?.memory.buffer.byteLength;
}

/**
 * Execute one supported LinearRegression task through the initialized model module.
 *
 * @param task - Linear task with contiguous typed buffers and explicit dimensions.
 * @returns A copied task result, or `undefined` when this realm has not initialized the module.
 * @throws {Error} If dimensions are invalid or the OLS system is singular.
 * @example
 * ```ts
 * const output = executeLinearRegressionWasmTask(task);
 * ```
 * @internal
 */
export function executeLinearRegressionWasmTask(task: WorkerTask): Float64Array | undefined {
	const exports = wasmExports;
	if (!exports) return undefined;
	switch (task.kind) {
		case 'linear-ols-statistics':
			return olsStatistics(exports, task);
		case 'linear-ols-solve':
			return olsSolve(exports, task);
		case 'linear-qr-partial':
			return qrPartial(exports, task);
		case 'linear-qr-solve':
			return qrSolve(exports, task);
		case 'optimizer-update':
			return optimizerUpdate(exports, task);
		case 'linear-gradient':
			return gradient(exports, task);
		default:
			return undefined;
	}
}

/**
 * Reduce gradients and apply the shared proximal SGD contract in the model module.
 *
 * @param exports - Initialized model-module exports.
 * @param task - Ordered gradients and update hyperparameters.
 * @returns Updated parameters followed by the mean loss in a copied buffer.
 * @throws {Error} If gradient shapes, rates, or parameter exclusions are invalid.
 * @example
 * ```ts
 * const updated = optimizerUpdate(exports, task);
 * ```
 */
function optimizerUpdate(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'optimizer-update' }>
): Float64Array {
	const { parameterCount, partials } = task;
	if (
		!Number.isSafeInteger(parameterCount) ||
		parameterCount < 1 ||
		task.state.length !== parameterCount ||
		partials.length < 1 ||
		!Number.isFinite(task.lossDivisor) ||
		task.lossDivisor <= 0 ||
		!Number.isFinite(task.learningRate) ||
		task.learningRate <= 0 ||
		!Number.isFinite(task.l1Rate) ||
		task.l1Rate < 0 ||
		!Number.isFinite(task.l2Rate) ||
		task.l2Rate < 0
	)
		throw new Error('Optimizer update configuration is invalid.');
	assertFinite(task.state, 'optimizer state');
	const partialStride = parameterCount + 1;
	const packedPartials = new Float64Array(partials.length * partialStride);
	for (let index = 0; index < partials.length; index += 1) {
		const partial = partials[index]!;
		if (partial.length !== partialStride)
			throw new Error('Optimizer gradient partial has invalid dimensions.');
		assertFinite(partial, 'optimizer partial');
		packedPartials.set(partial, index * partialStride);
	}
	const unregularized = task.unregularizedParameters ?? new Uint32Array();
	for (const index of unregularized)
		if (index >= parameterCount)
			throw new Error('Optimizer unregularized parameter index is invalid.');
	const outputLength = parameterCount + 1;
	const bytes =
		align8(task.state.byteLength) +
		align8(packedPartials.byteLength) +
		align8(unregularized.byteLength) +
		outputLength * Float64Array.BYTES_PER_ELEMENT;
	const base = allocateRegion(exports.memory, bytes);
	const statePointer = base;
	const partialsPointer = statePointer + align8(task.state.byteLength);
	const unregularizedPointer = partialsPointer + align8(packedPartials.byteLength);
	const outputPointer = unregularizedPointer + align8(unregularized.byteLength);
	new Float64Array(exports.memory.buffer, statePointer, task.state.length).set(task.state);
	new Float64Array(exports.memory.buffer, partialsPointer, packedPartials.length).set(
		packedPartials
	);
	new Uint32Array(exports.memory.buffer, unregularizedPointer, unregularized.length).set(
		unregularized
	);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	const status = exports.linear_optimizer_update(
		statePointer,
		partialsPointer,
		partials.length,
		parameterCount,
		task.lossDivisor,
		task.learningRate,
		task.l1Rate,
		task.l2Rate,
		unregularizedPointer,
		unregularized.length,
		outputPointer
	);
	if (status !== 1) throw new Error('LinearRegression optimizer update failed.');
	return output.slice();
}

/**
 * Compute one row shard's reduced QR factor in the LinearRegression module.
 *
 * @param exports - Initialized model-module exports.
 * @param task - Dense feature and target shard with explicit dimensions.
 * @returns Padded R, Qᵀy, and the squared target norm in a copied buffer.
 * @throws {Error} If dimensions or numeric inputs are invalid.
 * @example
 * ```ts
 * const partial = qrPartial(exports, task);
 * ```
 */
function qrPartial(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'linear-qr-partial' }>
): Float64Array {
	assertDimensions(task.features, task.rows, task.columns, 'QR features');
	if (!Number.isSafeInteger(task.rows) || task.rows < 1 || task.targets.length !== task.rows)
		throw new Error('LinearRegression QR targets have invalid dimensions.');
	assertFinite(task.features, 'QR features');
	assertFinite(task.targets, 'QR targets');
	const designColumns = task.columns + (task.fitIntercept ? 1 : 0);
	const scratchLength = task.rows * designColumns + 2 * task.rows;
	const outputLength = designColumns * designColumns + designColumns + 1;
	const bytes =
		align8(task.features.byteLength) +
		align8(task.targets.byteLength) +
		align8(scratchLength * Float64Array.BYTES_PER_ELEMENT) +
		outputLength * Float64Array.BYTES_PER_ELEMENT;
	const base = allocateRegion(exports.memory, bytes);
	const featuresPointer = base;
	const targetsPointer = featuresPointer + align8(task.features.byteLength);
	const scratchPointer = targetsPointer + align8(task.targets.byteLength);
	const outputPointer = scratchPointer + align8(scratchLength * 8);
	new Float64Array(exports.memory.buffer, featuresPointer, task.features.length).set(
		task.features
	);
	new Float64Array(exports.memory.buffer, targetsPointer, task.targets.length).set(task.targets);
	new Float64Array(exports.memory.buffer, scratchPointer, scratchLength).fill(0);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	exports.linear_qr_partial(
		featuresPointer,
		targetsPointer,
		task.rows,
		task.columns,
		task.fitIntercept ? 1 : 0,
		scratchPointer,
		outputPointer
	);
	return output.slice();
}

/**
 * Reduce deterministic QR partials and solve in the LinearRegression module.
 *
 * The solve minimizes
 * $$\min_\beta \|X\beta-y\|_2^2 + \frac{n\alpha}{2}\|D\beta\|_2^2,$$
 * where `D` excludes the intercept and explicitly unregularized features.
 *
 * @param exports - Initialized model-module exports.
 * @param task - Ordered shard factors and rank/regularization configuration.
 * @returns Coefficients, intercept, MSE, and numerical rank in a copied buffer.
 * @throws {Error} If partial shapes, options, or the WASM solve are invalid.
 * @example
 * ```ts
 * const solution = qrSolve(exports, task);
 * ```
 */
function qrSolve(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'linear-qr-solve' }>
): Float64Array {
	if (
		!Number.isSafeInteger(task.rows) ||
		task.rows < 1 ||
		!Number.isSafeInteger(task.columns) ||
		task.columns < 1 ||
		task.partials.length < 1 ||
		!Number.isFinite(task.regularization) ||
		task.regularization < 0 ||
		!Number.isFinite(task.rankTolerance) ||
		task.rankTolerance < 0
	)
		throw new Error('LinearRegression QR solver options are invalid.');
	const designColumns = task.columns + (task.fitIntercept ? 1 : 0);
	const partialStride = designColumns * designColumns + designColumns + 1;
	const partials = new Float64Array(task.partials.length * partialStride);
	for (let index = 0; index < task.partials.length; index += 1) {
		const partial = task.partials[index]!;
		if (partial.length !== partialStride)
			throw new Error('LinearRegression QR partial has invalid dimensions.');
		assertFinite(partial, 'QR partial');
		partials.set(partial, index * partialStride);
	}
	const unregularized = task.unregularizedFeatures ?? new Uint32Array();
	for (const feature of unregularized)
		if (feature >= task.columns)
			throw new Error('LinearRegression unregularized feature index is invalid.');
	const dataRows = task.partials.length * designColumns;
	const solveRows = dataRows + (task.regularization > 0 ? designColumns : 0);
	const scratchLength = solveRows * designColumns + 2 * solveRows + designColumns;
	const outputLength = task.columns + 3;
	const permutationBytes = designColumns * Uint32Array.BYTES_PER_ELEMENT;
	const bytes =
		align8(partials.byteLength) +
		align8(unregularized.byteLength) +
		align8(scratchLength * Float64Array.BYTES_PER_ELEMENT) +
		align8(permutationBytes) +
		outputLength * Float64Array.BYTES_PER_ELEMENT;
	const base = allocateRegion(exports.memory, bytes);
	const partialsPointer = base;
	const unregularizedPointer = partialsPointer + align8(partials.byteLength);
	const scratchPointer = unregularizedPointer + align8(unregularized.byteLength);
	const permutationPointer = scratchPointer + align8(scratchLength * 8);
	const outputPointer = permutationPointer + align8(permutationBytes);
	new Float64Array(exports.memory.buffer, partialsPointer, partials.length).set(partials);
	new Uint32Array(exports.memory.buffer, unregularizedPointer, unregularized.length).set(
		unregularized
	);
	new Float64Array(exports.memory.buffer, scratchPointer, scratchLength).fill(0);
	new Uint32Array(exports.memory.buffer, permutationPointer, designColumns).fill(0);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	const status = exports.linear_qr_solve(
		partialsPointer,
		task.partials.length,
		task.rows,
		task.columns,
		task.fitIntercept ? 1 : 0,
		task.regularization,
		unregularizedPointer,
		unregularized.length,
		task.rankTolerance,
		scratchPointer,
		permutationPointer,
		outputPointer
	);
	if (status !== 1) throw new Error('LinearRegression QR least-squares solve failed.');
	return output.slice();
}

/**
 * Predict with the initialized LinearRegression module.
 *
 * @param features - Flat row-major feature values.
 * @param weights - One coefficient per feature.
 * @param rows - Number of samples in `features`.
 * @param columns - Number of feature columns.
 * @param bias - Intercept added to each prediction.
 * @returns Copied predictions, or `undefined` when the module is not initialized.
 * @throws {Error} If feature or weight dimensions do not match.
 * @example
 * ```ts
 * const predictions = predictLinearRegressionWasm(features, weights, 2, 1, 0.5);
 * ```
 * @internal
 */
export function predictLinearRegressionWasm(
	features: Float64Array,
	weights: Float64Array,
	rows: number,
	columns: number,
	bias: number
): Float64Array | undefined {
	const exports = wasmExports;
	if (!exports) return undefined;
	assertDimensions(features, rows, columns, 'features');
	if (weights.length !== columns)
		throw new Error('LinearRegression weights have invalid dimensions.');
	const bytes =
		align8(features.byteLength) +
		align8(weights.byteLength) +
		rows * Float64Array.BYTES_PER_ELEMENT;
	const base = allocateRegion(exports.memory, bytes);
	const featurePointer = base;
	const weightsPointer = featurePointer + align8(features.byteLength);
	const outputPointer = weightsPointer + align8(weights.byteLength);
	new Float64Array(exports.memory.buffer, featurePointer, features.length).set(features);
	new Float64Array(exports.memory.buffer, weightsPointer, weights.length).set(weights);
	const output = new Float64Array(exports.memory.buffer, outputPointer, rows);
	output.fill(0);
	exports.linear_predict(featurePointer, weightsPointer, rows, columns, bias, outputPointer);
	return output.slice();
}

/**
 * Calculate OLS shard statistics in the LinearRegression module.
 *
 * @param exports - Initialized module exports.
 * @param task - OLS statistics task and its shard buffers.
 * @returns A copied packed sufficient-statistics buffer.
 * @throws {Error} If feature or target dimensions are inconsistent.
 * @example
 * ```ts
 * const statistics = olsStatistics(exports, task);
 * ```
 */
function olsStatistics(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'linear-ols-statistics' }>
): Float64Array {
	assertDimensions(task.features, task.rows, task.columns, 'features');
	if (task.targets.length !== task.rows)
		throw new Error('LinearRegression targets have invalid dimensions.');
	const outputLength = task.columns * task.columns + 2 * task.columns + 2;
	const bytes =
		align8(task.features.byteLength) + align8(task.targets.byteLength) + outputLength * 8;
	const base = allocateRegion(exports.memory, bytes);
	const featurePointer = base;
	const targetPointer = featurePointer + align8(task.features.byteLength);
	const outputPointer = targetPointer + align8(task.targets.byteLength);
	new Float64Array(exports.memory.buffer, featurePointer, task.features.length).set(
		task.features
	);
	new Float64Array(exports.memory.buffer, targetPointer, task.targets.length).set(task.targets);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	exports.linear_ols_statistics(
		featurePointer,
		targetPointer,
		task.rows,
		task.columns,
		outputPointer
	);
	return output.slice();
}

/**
 * Solve OLS sufficient statistics in the LinearRegression module.
 *
 * @param exports - Initialized module exports.
 * @param task - Reduced sufficient statistics and solver options.
 * @returns Coefficients, intercept, and loss in a copied buffer.
 * @throws {Error} If statistics have invalid dimensions or the system is singular.
 * @example
 * ```ts
 * const solution = olsSolve(exports, task);
 * ```
 */
function olsSolve(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'linear-ols-solve' }>
): Float64Array {
	const { columns, rows } = task;
	const expectedStatistics = columns * columns + 2 * columns + 2;
	if (task.statistics.length !== expectedStatistics)
		throw new Error('LinearRegression OLS statistics have invalid dimensions.');
	const scratchLength = columns * columns + columns;
	const outputLength = columns + 2;
	const bytes =
		align8(task.statistics.byteLength) +
		align8(task.unregularizedFeatures?.byteLength ?? 0) +
		align8(scratchLength * 8) +
		outputLength * 8;
	const base = allocateRegion(exports.memory, bytes);
	const statisticsPointer = base;
	const unregularizedPointer = statisticsPointer + align8(task.statistics.byteLength);
	const scratchPointer =
		unregularizedPointer + align8(task.unregularizedFeatures?.byteLength ?? 0);
	const outputPointer = scratchPointer + align8(scratchLength * 8);
	new Float64Array(exports.memory.buffer, statisticsPointer, task.statistics.length).set(
		task.statistics
	);
	const unregularized = task.unregularizedFeatures ?? new Uint32Array();
	new Uint32Array(exports.memory.buffer, unregularizedPointer, unregularized.length).set(
		unregularized
	);
	new Float64Array(exports.memory.buffer, scratchPointer, scratchLength).fill(0);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	const status = exports.linear_ols_solve(
		statisticsPointer,
		rows,
		columns,
		task.fitIntercept ? 1 : 0,
		task.regularization,
		unregularizedPointer,
		unregularized.length,
		scratchPointer,
		outputPointer
	);
	if (status !== 1) throw new Error('LinearRegression OLS solver found a singular system.');
	return output.slice();
}

/**
 * Calculate one row-shard SGD gradient in the LinearRegression module.
 *
 * @param exports - Initialized module exports.
 * @param task - Gradient task with shard data and current parameters.
 * @returns A copied packed gradient and loss buffer.
 * @throws {Error} If feature, target, or weight dimensions are inconsistent.
 * @example
 * ```ts
 * const gradientResult = gradient(exports, task);
 * ```
 */
function gradient(
	exports: LinearRegressionWasmExports,
	task: Extract<WorkerTask, { kind: 'linear-gradient' }>
): Float64Array {
	assertDimensions(task.features, task.rows, task.columns, 'features');
	if (task.targets.length !== task.rows || task.weights.length !== task.columns)
		throw new Error('LinearRegression gradient inputs have invalid dimensions.');
	const outputLength = task.columns + 2;
	const bytes =
		align8(task.features.byteLength) +
		align8(task.targets.byteLength) +
		align8(task.weights.byteLength) +
		outputLength * 8;
	const base = allocateRegion(exports.memory, bytes);
	const featurePointer = base;
	const targetPointer = featurePointer + align8(task.features.byteLength);
	const weightsPointer = targetPointer + align8(task.targets.byteLength);
	const outputPointer = weightsPointer + align8(task.weights.byteLength);
	new Float64Array(exports.memory.buffer, featurePointer, task.features.length).set(
		task.features
	);
	new Float64Array(exports.memory.buffer, targetPointer, task.targets.length).set(task.targets);
	new Float64Array(exports.memory.buffer, weightsPointer, task.weights.length).set(task.weights);
	const output = new Float64Array(exports.memory.buffer, outputPointer, outputLength);
	output.fill(0);
	exports.linear_gradient(
		featurePointer,
		targetPointer,
		weightsPointer,
		task.rows,
		task.columns,
		task.totalRows,
		task.bias,
		outputPointer
	);
	return output.slice();
}

/**
 * Validate a row-major feature buffer against its dimensions.
 *
 * @param values - Flat numeric buffer to validate.
 * @param rows - Expected row count.
 * @param columns - Expected column count.
 * @param label - Name used in the error message.
 * @returns Nothing when dimensions match.
 * @throws {Error} If dimensions are unsafe or the buffer length is inconsistent.
 * @example
 * ```ts
 * assertDimensions(new Float64Array([1, 2]), 1, 2, 'features');
 * ```
 */
function assertDimensions(
	values: Float64Array,
	rows: number,
	columns: number,
	label: string
): void {
	if (
		!Number.isSafeInteger(rows) ||
		!Number.isSafeInteger(columns) ||
		values.length !== rows * columns
	)
		throw new Error(`LinearRegression ${label} buffer does not match its dimensions.`);
}

/**
 * Reject non-finite values at the WebAssembly task boundary.
 *
 * @param values - Numeric task buffer to inspect.
 * @param label - Name used in the error message.
 * @returns Nothing when all values are finite.
 * @throws {Error} If a value is NaN or infinite.
 * @example
 * ```ts
 * assertFinite(new Float64Array([1, 2]), 'features');
 * ```
 */
function assertFinite(values: Float64Array, label: string): void {
	if (values.some((value) => !Number.isFinite(value)))
		throw new Error(`LinearRegression ${label} contain NaN or infinity.`);
}

/**
 * Reserve an aligned scratch region at the end of the module's linear memory.
 *
 * @param memory - Memory exported by the initialized module.
 * @param byteLength - Number of bytes required by the current task.
 * @returns An aligned byte offset for the task buffers.
 * @throws {RangeError} If WebAssembly memory cannot grow to fit the requested region.
 * @example
 * ```ts
 * const pointer = allocateRegion(exports.memory, 1024);
 * ```
 */
function allocateRegion(memory: WebAssembly.Memory, byteLength: number): number {
	const requiredBytes = align8(byteLength);
	const additionalPages = Math.ceil((requiredBytes - memory.buffer.byteLength) / 65536);
	if (additionalPages > 0) memory.grow(additionalPages);
	return align8(memory.buffer.byteLength - requiredBytes);
}

/**
 * Round a byte length up to the next eight-byte boundary.
 *
 * @param value - Byte length to align.
 * @returns Aligned byte length.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const alignedLength = align8(9);
 * ```
 */
function align8(value: number): number {
	return (value + 7) & ~7;
}
