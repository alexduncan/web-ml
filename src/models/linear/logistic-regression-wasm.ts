import type { WorkerTask } from '../../training/worker-protocol';

const ABI = 1;
const ARTIFACT = 'logistic-regression.v1.wasm';

interface LogisticWasmExports {
	readonly memory: WebAssembly.Memory;
	abi_version(): number;
	logistic_gradient(
		features: number,
		targets: number,
		sampleWeights: number,
		normalizers: number,
		weights: number,
		biases: number,
		rows: number,
		columns: number,
		outputs: number,
		result: number
	): void;
	logistic_update(
		state: number,
		partials: number,
		partialCount: number,
		columns: number,
		outputs: number,
		learningRate: number,
		l1Rate: number,
		l2Rate: number,
		fitIntercept: number,
		result: number
	): void;
	logistic_predict(
		features: number,
		weights: number,
		biases: number,
		rows: number,
		columns: number,
		outputs: number,
		result: number
	): void;
}

let wasmExports: LogisticWasmExports | undefined;
let modulePromise: Promise<LogisticWasmExports> | undefined;

/**
 * Initialize the per-realm LogisticRegression WASM module.
 * @returns A promise resolved after exports and ABI validation.
 * @throws {Error} If the artifact cannot load or exports an incompatible ABI.
 * @example
 * ```ts
 * await initializeLogisticRegressionWasm();
 * ```
 * @internal
 */
export async function initializeLogisticRegressionWasm(
	url: URL = new URL(`./wasm/${ARTIFACT}`, import.meta.url)
): Promise<void> {
	if (wasmExports) return;
	if (!modulePromise) {
		const pending = fetch(url).then(async (response) => {
			if (!response.ok)
				throw new Error(`Unable to load LogisticRegression WASM: ${response.status}.`);
			const { instance } = await WebAssembly.instantiate(await response.arrayBuffer());
			const exports = instance.exports as unknown as LogisticWasmExports;
			if (
				!(exports.memory instanceof WebAssembly.Memory) ||
				typeof exports.abi_version !== 'function' ||
				exports.abi_version() !== ABI
			)
				throw new Error('The LogisticRegression WASM module has an incompatible ABI.');
			for (const name of ['logistic_gradient', 'logistic_update', 'logistic_predict'])
				if (typeof exports[name as keyof LogisticWasmExports] !== 'function')
					throw new Error(`The LogisticRegression WASM module is missing ${name}.`);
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

/** Execute one logistic gradient or update task using copied WASM buffers.
 * @param task - The typed worker task to execute.
 * @returns A copied numeric result, or undefined before WASM initialization.
 * @throws {Error} If task buffers do not match the declared dimensions.
 * @example
 * ```ts
 * const partial = executeLogisticRegressionWasmTask(task);
 * ```
 * @internal
 */
export function executeLogisticRegressionWasmTask(task: WorkerTask): Float64Array | undefined {
	const exports = wasmExports;
	if (!exports) return undefined;
	if (task.kind === 'logistic-gradient') return gradient(exports, task);
	if (task.kind === 'logistic-update') return update(exports, task);
	return undefined;
}

/** Predict independent sigmoid probabilities through the initialized module.
 * @param features - Flat row-major feature buffer.
 * @param weights - Flat output-major coefficient buffer.
 * @param biases - One intercept per output.
 * @param rows - Number of samples.
 * @param columns - Number of feature columns.
 * @param outputs - Number of independent class outputs.
 * @returns Copied row-major probability buffer, or undefined before initialization.
 * @throws {Error} If array dimensions do not match.
 * @example
 * ```ts
 * const probabilities = predictLogisticRegressionWasm(features, weights, biases, 2, 3, 1);
 * ```
 * @internal
 */
export function predictLogisticRegressionWasm(
	features: Float64Array,
	weights: Float64Array,
	biases: Float64Array,
	rows: number,
	columns: number,
	outputs: number
): Float64Array | undefined {
	const exports = wasmExports;
	if (!exports) return undefined;
	assertLength(features.length, rows * columns, 'features');
	assertLength(weights.length, outputs * columns, 'weights');
	assertLength(biases.length, outputs, 'biases');
	const featureBytes = align8(features.byteLength);
	const weightBytes = align8(weights.byteLength);
	const biasBytes = align8(biases.byteLength);
	const outputBytes = rows * outputs * 8;
	const base = allocate(exports.memory, featureBytes + weightBytes + biasBytes + outputBytes);
	const featurePointer = base;
	const weightPointer = featurePointer + featureBytes;
	const biasPointer = weightPointer + weightBytes;
	const outputPointer = biasPointer + biasBytes;
	new Float64Array(exports.memory.buffer, featurePointer, features.length).set(features);
	new Float64Array(exports.memory.buffer, weightPointer, weights.length).set(weights);
	new Float64Array(exports.memory.buffer, biasPointer, biases.length).set(biases);
	exports.logistic_predict(
		featurePointer,
		weightPointer,
		biasPointer,
		rows,
		columns,
		outputs,
		outputPointer
	);
	return new Float64Array(exports.memory.buffer, outputPointer, rows * outputs).slice();
}

function gradient(
	exports: LogisticWasmExports,
	task: Extract<WorkerTask, { kind: 'logistic-gradient' }>
): Float64Array {
	assertLength(task.features.length, task.rows * task.columns, 'features');
	assertLength(task.targets.length, task.rows * task.outputs, 'targets');
	assertLength(task.sampleWeights.length, task.rows * task.outputs, 'sampleWeights');
	assertLength(task.normalizers.length, task.outputs, 'normalizers');
	assertLength(task.weights.length, task.outputs * task.columns, 'weights');
	assertLength(task.biases.length, task.outputs, 'biases');
	if (task.normalizers.some((value) => !Number.isFinite(value) || value <= 0))
		throw new Error('LogisticRegression normalizers must be positive finite numbers.');
	const buffers = [
		task.features,
		task.targets,
		task.sampleWeights,
		task.normalizers,
		task.weights,
		task.biases
	];
	const outputLength = task.outputs * (task.columns + 2);
	const offsets = offsetsFor(
		buffers.map((buffer) => buffer.byteLength),
		outputLength * 8
	);
	const base = allocate(exports.memory, offsets.total);
	buffers.forEach((buffer, index) =>
		new Uint8Array(exports.memory.buffer, base + offsets.values[index]!, buffer.byteLength).set(
			new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength)
		)
	);
	const output = base + offsets.output;
	exports.logistic_gradient(
		base + offsets.values[0]!,
		base + offsets.values[1]!,
		base + offsets.values[2]!,
		base + offsets.values[3]!,
		base + offsets.values[4]!,
		base + offsets.values[5]!,
		task.rows,
		task.columns,
		task.outputs,
		output
	);
	return new Float64Array(exports.memory.buffer, output, outputLength).slice();
}

function update(
	exports: LogisticWasmExports,
	task: Extract<WorkerTask, { kind: 'logistic-update' }>
): Float64Array {
	const parameterCount = task.outputs * (task.columns + 1);
	const partialLength = task.outputs * (task.columns + 2);
	assertLength(task.state.length, parameterCount, 'state');
	for (const partial of task.partials) assertLength(partial.length, partialLength, 'partial');
	const partials = new Float64Array(task.partials.length * partialLength);
	task.partials.forEach((partial, index) => partials.set(partial, index * partialLength));
	const stateBytes = align8(task.state.byteLength);
	const partialBytes = align8(partials.byteLength);
	const outputBytes = (parameterCount + 1) * 8;
	const base = allocate(exports.memory, stateBytes + partialBytes + outputBytes);
	const partialPointer = base + stateBytes;
	const outputPointer = partialPointer + partialBytes;
	new Float64Array(exports.memory.buffer, base, task.state.length).set(task.state);
	new Float64Array(exports.memory.buffer, partialPointer, partials.length).set(partials);
	exports.logistic_update(
		base,
		partialPointer,
		task.partials.length,
		task.columns,
		task.outputs,
		task.learningRate,
		task.l1Rate,
		task.l2Rate,
		task.fitIntercept ? 1 : 0,
		outputPointer
	);
	return new Float64Array(exports.memory.buffer, outputPointer, parameterCount + 1).slice();
}

function offsetsFor(
	lengths: readonly number[],
	outputBytes: number
): { values: number[]; output: number; total: number } {
	const values: number[] = [];
	let offset = 0;
	for (const length of lengths) {
		values.push(offset);
		offset += align8(length);
	}
	return { values, output: offset, total: offset + outputBytes };
}

function allocate(memory: WebAssembly.Memory, bytes: number): number {
	if (!Number.isSafeInteger(bytes) || bytes < 8)
		throw new Error('Invalid LogisticRegression WASM allocation size.');
	const base = 8;
	const required = base + bytes;
	if (required > memory.buffer.byteLength)
		memory.grow(Math.ceil((required - memory.buffer.byteLength) / 65536));
	return base;
}

function align8(value: number): number {
	return Math.ceil(value / 8) * 8;
}

function assertLength(actual: number, expected: number, name: string): void {
	if (!Number.isSafeInteger(expected) || expected < 0 || actual !== expected)
		throw new Error(`LogisticRegression ${name} buffer does not match its dimensions.`);
}
