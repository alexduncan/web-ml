import type { ClassificationLabel } from '../../types';
import type { SVCOptions, SVROptions, SVMKernel, SVMModelState } from './types';
import type { WorkerProgressUpdate } from '../../training/worker-protocol';

interface EmscriptenModule {
	readonly HEAPF64: Float64Array;
	readonly HEAP32: Int32Array;
	readonly HEAPU8: Uint8Array;
	_malloc(bytes: number): number;
	_free(pointer: number): void;
	_webml_svm_version(): number;
	_webml_svm_bridge_abi_version(): number;
	_webml_svm_was_cancelled(): number;
	_webml_svm_test_configure(iterationLimit: number, omitGap: number): void;
	_webml_svm_test_termination(): number;
	_webml_svm_test_live_models(): number;
	_webml_svm_test_heap_bytes(): number;
	addFunction(
		callback: (calibrating: number, finalCall: number) => number,
		signature: 'iii'
	): number;
	addFunction(
		callback: (
			iterations: number,
			gapAvailable: number,
			gap: number,
			support: number,
			bounded: number,
			calibrating: number,
			finalCall: number
		) => void,
		signature: 'viidiiii'
	): number;
	removeFunction(index: number): void;
	_webml_svm_last_error(): number;
	_webml_svm_fit(
		features: number,
		targets: number,
		rows: number,
		columns: number,
		kind: number,
		kernel: number,
		degree: number,
		gamma: number,
		coef0: number,
		C: number,
		epsilon: number,
		tolerance: number,
		probability: number,
		weightCount: number,
		weightLabels: number,
		weights: number,
		liveMetrics: number,
		poll: number,
		emit: number
	): number;
	_webml_svm_get_int(handle: number, field: number): number;
	_webml_svm_copy_values(
		handle: number,
		field: number,
		destination: number,
		length: number
	): number;
	_webml_svm_copy_support_vectors(handle: number, destination: number, length: number): number;
	_webml_svm_predict(
		handle: number,
		features: number,
		rows: number,
		columns: number,
		predictions: number,
		decisionValues: number,
		probabilities: number
	): number;
	_webml_svm_import(
		kind: number,
		featureCount: number,
		nrClass: number,
		supportCount: number,
		kernel: number,
		degree: number,
		gamma: number,
		coef0: number,
		C: number,
		epsilon: number,
		tolerance: number,
		probability: number,
		supportVectors: number,
		coefficients: number,
		rho: number,
		labels: number,
		nSupport: number,
		probabilityA: number,
		probabilityB: number
	): number;
	_webml_svm_destroy(handle: number): void;
}

type ModuleFactory = (options: {
	locateFile: (path: string) => string;
}) => Promise<EmscriptenModule>;

let modulePromise: Promise<EmscriptenModule> | undefined;

/**
 * Initialize the LIBSVM WebAssembly runtime for this JavaScript realm.
 *
 * The initialized module is private to the current realm. A separate call from a
 * worker initializes that worker's own module and memory.
 *
 * @returns A promise that resolves when the LIBSVM module is ready.
 * @throws If the packaged WebAssembly files are missing or fail to initialize.
 * @example
 * ```ts
 * await initializeSvmWasm(); // Required only when importing model state in this realm.
 * ```
 */
export async function initializeSvmWasm(): Promise<void> {
	await getModule();
}

/** Require a previously initialized SVM runtime before touching array/WASM state. */
export function assertSvmWasmInitialized(): void {
	getModuleSync();
}

/** Reject stale bridges before use.
 * @param module - Candidate runtime exports.
 * @returns Nothing when the bridge is compatible.
 * @throws If required ABI exports or callback methods are absent or incompatible.
 * @example
 * ```ts
 * assertSvmBridgeAbi(runtime);
 * ```
 * @internal
 */
export function assertSvmBridgeAbi(module: {
	_webml_svm_bridge_abi_version?: () => number;
	_webml_svm_was_cancelled?: () => number;
	addFunction?: unknown;
	removeFunction?: unknown;
}): void {
	if (
		typeof module._webml_svm_bridge_abi_version !== 'function' ||
		module._webml_svm_bridge_abi_version() !== 2 ||
		typeof module._webml_svm_was_cancelled !== 'function' ||
		typeof module.addFunction !== 'function' ||
		typeof module.removeFunction !== 'function'
	)
		throw new Error('The packaged LIBSVM bridge ABI is incompatible.');
}

/** Train one LIBSVM model and retain its handle in the current realm. */
export function trainNativeSvm(
	kind: 'svc' | 'svr',
	features: Float64Array,
	targets: Float64Array,
	rows: number,
	columns: number,
	options: SVCOptions | SVROptions,
	resolvedGamma: number,
	classLabels?: readonly ClassificationLabel[],
	weightOverrides?: readonly { label: number; weight: number }[],
	progress?: {
		readonly isCancelled?: () => boolean;
		readonly report?: (update: WorkerProgressUpdate) => void;
		readonly total: number;
		readonly liveMetrics: boolean;
		readonly testPoll?: (calibrating: boolean, finalCall: boolean) => number;
	}
): { readonly handle: number; readonly state: SVMModelState } {
	const module = getModuleSync();
	const allocations: number[] = [];
	const callbacks: number[] = [];
	let callbackError: unknown;
	let callbackFailed = false;
	let completed = 0;
	let lastEmission = -Infinity;
	try {
		const featurePointer = allocateF64(module, features, allocations);
		const targetPointer = allocateF64(module, targets, allocations);
		const weights = weightOverrides ?? [];
		const labelsPointer = allocateI32(
			module,
			Int32Array.from(weights, ({ label }) => label),
			allocations
		);
		const weightsPointer = allocateF64(
			module,
			Float64Array.from(weights, ({ weight }) => weight),
			allocations
		);
		const poll = module.addFunction((calibrating, finalCall) => {
			try {
				if (callbackFailed) return 1;
				if (progress?.testPoll)
					return progress.testPoll(Boolean(calibrating), Boolean(finalCall));
				if (progress?.isCancelled?.()) return 1;
				return finalCall || performance.now() - lastEmission >= 50 ? 2 : 0;
			} catch (error) {
				callbackError = error;
				callbackFailed = true;
				return 1;
			}
		}, 'iii');
		callbacks.push(poll);
		const emit = module.addFunction(
			(iterations, gapAvailable, gap, support, bounded, calibrating, finalCall) => {
				try {
					lastEmission = performance.now();
					if (finalCall && !calibrating) completed++;
					const metrics = progress?.liveMetrics
						? {
								solverIterations: iterations,
								supportVectors: support,
								boundedSupportVectors: bounded,
								calibrating,
								...(gapAvailable && Number.isFinite(gap)
									? { maxKktViolation: gap }
									: {})
							}
						: undefined;
					progress?.report?.({
						completed,
						total: progress.total,
						...(metrics ? { metrics } : {}),
						force: Boolean(finalCall)
					});
				} catch (error) {
					callbackError = error;
					callbackFailed = true;
				}
			},
			'viidiiii'
		);
		callbacks.push(emit);
		const handle = module._webml_svm_fit(
			featurePointer,
			targetPointer,
			rows,
			columns,
			kind === 'svc' ? 0 : 1,
			kernelCode(options.kernel ?? 'rbf'),
			options.degree ?? 3,
			resolvedGamma,
			options.coef0 ?? 0,
			options.C ?? 1,
			kind === 'svr' ? ((options as SVROptions).epsilon ?? 0.1) : 0.1,
			options.tol ?? 1e-3,
			kind === 'svc' && (options as SVCOptions).probability ? 1 : 0,
			weights.length,
			labelsPointer,
			weightsPointer,
			progress?.liveMetrics ? 1 : 0,
			poll,
			emit
		);
		if (callbackFailed) {
			if (handle) module._webml_svm_destroy(handle);
			throw callbackError;
		}
		if (!handle && module._webml_svm_was_cancelled()) throw new Error('__WEB_ML_CANCELLED__');
		if (!handle) throw new Error(readLastError(module));
		try {
			return {
				handle,
				state: exportNativeSvm(module, handle, kind, options, classLabels, resolvedGamma)
			};
		} catch (error) {
			module._webml_svm_destroy(handle);
			throw error;
		}
	} finally {
		try {
			for (const callback of callbacks) module.removeFunction(callback);
		} finally {
			freeAllocations(module, allocations);
		}
	}
}

/** Run a synchronous native solver test with scoped iteration and gap controls.
 * @param iterationLimit - Test-only maximum, or zero for the normal limit.
 * @param omitGap - Simulate unavailable extrema.
 * @param run - Synchronous fit to exercise.
 * @returns The callback result and native termination code.
 * @throws Propagates callback or runtime errors after restoring the controls.
 * @example
 * ```ts
 * const { result } = withSvmTestSettings(1, true, () => 42);
 * ```
 * @internal
 */
export function withSvmTestSettings<T>(
	iterationLimit: number,
	omitGap: boolean,
	run: () => T
): { result: T; termination: number } {
	const module = getModuleSync();
	module._webml_svm_test_configure(iterationLimit, omitGap ? 1 : 0);
	try {
		const result = run();
		return { result, termination: module._webml_svm_test_termination() };
	} finally {
		module._webml_svm_test_configure(0, 0);
	}
}

/** Read native allocator and handle counts for ownership tests.
 * @returns Allocated heap bytes and live bridge model count.
 * @throws If the native runtime is not initialized.
 * @example
 * ```ts
 * const { heapBytes } = svmTestOwnership();
 * ```
 * @internal
 */
export function svmTestOwnership(): { heapBytes: number; liveModels: number } {
	const module = getModuleSync();
	return {
		heapBytes: module._webml_svm_test_heap_bytes(),
		liveModels: module._webml_svm_test_live_models()
	};
}

/** Run a synchronous test in a separately initialized native module.
 * @param run - Test callback executed with the fresh module.
 * @returns The callback result.
 * @throws If initialization or the callback fails.
 * @example
 * ```ts
 * const result = await withFreshSvmTestModule(() => 42);
 * ```
 * @internal
 */
export async function withFreshSvmTestModule<T>(run: () => T): Promise<T> {
	const wasmUrl = new URL('./wasm/libsvm.js', import.meta.url);
	const loaded: { default: ModuleFactory } = await import(wasmUrl.href);
	const fresh = await loaded.default({ locateFile: (path) => new URL(path, wasmUrl).href });
	if (fresh._webml_svm_version() !== 337)
		throw new Error('The packaged LIBSVM bridge ABI is incompatible.');
	assertSvmBridgeAbi(fresh);
	const previous = loadedModule;
	loadedModule = fresh;
	try {
		return run();
	} finally {
		loadedModule = previous;
	}
}

/** Exercise registration failure against the real module and restore its methods.
 * @param run - Callback that catches the expected registration failure.
 * @returns The number of registered callbacks removed.
 * @throws If the callback or native runtime fails.
 * @example
 * ```ts
 * const removed = withSvmTestRegistrationFailure(() => {});
 * ```
 * @internal
 */
export function withSvmTestRegistrationFailure(run: () => void): number {
	const module = getModuleSync();
	const add = module.addFunction;
	const remove = module.removeFunction;
	let registrations = 0,
		removals = 0;
	module.addFunction = new Proxy(add, {
		apply(target, thisArg, args) {
			if (++registrations === 2) throw new Error('callback registration failed');
			return Reflect.apply(target, thisArg, args);
		}
	});
	module.removeFunction = (index) => {
		removals++;
		remove(index);
	};
	try {
		run();
		return removals;
	} finally {
		module.addFunction = add;
		module.removeFunction = remove;
	}
}

/** Rebuild a private LIBSVM handle from portable model state. */
export function importNativeSvm(state: SVMModelState): number {
	const module = getModuleSync();
	validateModelState(state);
	const allocations: number[] = [];
	try {
		const supportPointer = allocateF64(module, state.supportVectors, allocations);
		const coefficientPointer = allocateF64(module, state.dualCoefficients, allocations);
		const rhoPointer = allocateF64(module, state.rho, allocations);
		const labelPointer = allocateF64(module, state.modelLabels, allocations);
		const nSupportPointer = allocateF64(module, Float64Array.from(state.nSupport), allocations);
		const probabilityAPointer = allocateF64(module, state.probabilityA, allocations);
		const probabilityBPointer = allocateF64(module, state.probabilityB, allocations);
		const options = state.options;
		const handle = module._webml_svm_import(
			state.kind === 'svc' ? 0 : 1,
			state.featureCount,
			state.kind === 'svc' ? state.classLabels!.length : 2,
			state.supportVectors.length / state.featureCount,
			kernelCode(options.kernel ?? 'rbf'),
			options.degree ?? 3,
			state.resolvedGamma,
			options.coef0 ?? 0,
			options.C ?? 1,
			state.kind === 'svr' ? ((options as SVROptions).epsilon ?? 0.1) : 0.1,
			options.tol ?? 1e-3,
			state.kind === 'svc' && (options as SVCOptions).probability ? 1 : 0,
			supportPointer,
			coefficientPointer,
			rhoPointer,
			labelPointer,
			nSupportPointer,
			probabilityAPointer,
			probabilityBPointer
		);
		if (!handle) throw new Error(readLastError(module));
		return handle;
	} finally {
		freeAllocations(module, allocations);
	}
}

/** Run LIBSVM prediction, returning encoded labels/values and optional decision data. */
export function predictNativeSvm(
	handle: number,
	features: Float64Array,
	rows: number,
	columns: number,
	decisionCount: number,
	classCount: number,
	withProbabilities: boolean
): {
	readonly predictions: Float64Array;
	readonly decisions: Float64Array;
	readonly probabilities: Float64Array;
} {
	const module = getModuleSync();
	const allocations: number[] = [];
	try {
		const featurePointer = allocateF64(module, features, allocations);
		const predictionPointer = allocateBytes(
			module,
			rows * Float64Array.BYTES_PER_ELEMENT,
			allocations
		);
		const decisionLength = withProbabilities ? 0 : rows * decisionCount;
		const decisionPointer = allocateBytes(
			module,
			decisionLength * Float64Array.BYTES_PER_ELEMENT,
			allocations
		);
		const probabilityLength = withProbabilities ? rows * classCount : 0;
		const probabilityPointer = allocateBytes(
			module,
			probabilityLength * Float64Array.BYTES_PER_ELEMENT,
			allocations
		);
		if (
			!module._webml_svm_predict(
				handle,
				featurePointer,
				rows,
				columns,
				predictionPointer,
				decisionPointer,
				probabilityPointer
			)
		)
			throw new Error('LIBSVM prediction failed.');
		return {
			predictions: copyF64(module, predictionPointer, rows),
			decisions: copyF64(module, decisionPointer, decisionLength),
			probabilities: copyF64(module, probabilityPointer, probabilityLength)
		};
	} finally {
		freeAllocations(module, allocations);
	}
}

/** Release a native model owned by the current realm. */
export function destroyNativeSvm(handle: number | undefined): void {
	if (handle !== undefined) getModuleSync()._webml_svm_destroy(handle);
}

function exportNativeSvm(
	module: EmscriptenModule,
	handle: number,
	kind: 'svc' | 'svr',
	options: SVCOptions | SVROptions,
	classLabels: readonly ClassificationLabel[] | undefined,
	resolvedGamma: number
): SVMModelState {
	const nrClass = module._webml_svm_get_int(handle, 0);
	const supportCount = module._webml_svm_get_int(handle, 1);
	const coefficientRows = module._webml_svm_get_int(handle, 2);
	const decisionCount = module._webml_svm_get_int(handle, 3);
	const labelCount = module._webml_svm_get_int(handle, 4);
	const probabilityCount = module._webml_svm_get_int(handle, 5);
	const featureCount = module._webml_svm_get_int(handle, 6);
	const rho = copyNativeValues(module, handle, 0, decisionCount);
	const modelLabels = copyNativeValues(module, handle, 1, labelCount);
	const nSupport = Uint32Array.from(copyNativeValues(module, handle, 2, labelCount));
	const dualCoefficients = copyNativeValues(module, handle, 3, coefficientRows * supportCount);
	const supportVectors = new Float64Array(supportCount * featureCount);
	copyToWasm(module, supportVectors, (pointer) =>
		module._webml_svm_copy_support_vectors(handle, pointer, supportVectors.length)
	);
	const probabilityA = copyNativeValues(module, handle, 4, probabilityCount);
	const probabilityB = copyNativeValues(module, handle, 5, probabilityCount);
	void nrClass;
	return {
		version: 1,
		kind,
		featureCount,
		options: { ...options },
		resolvedGamma,
		supportVectors,
		dualCoefficients,
		coefficientShape: [coefficientRows, supportCount],
		rho,
		modelLabels,
		nSupport,
		probabilityA,
		probabilityB,
		...(kind === 'svc' ? { classLabels: [...(classLabels ?? [])] } : {})
	};
}

function copyNativeValues(
	module: EmscriptenModule,
	handle: number,
	field: number,
	length: number
): Float64Array {
	const result = new Float64Array(length);
	if (length === 0) return result;
	copyToWasm(module, result, (pointer) =>
		module._webml_svm_copy_values(handle, field, pointer, length)
	);
	return result;
}

function copyToWasm(
	module: EmscriptenModule,
	result: Float64Array,
	copy: (destination: number) => number
): void {
	if (result.length === 0) return;
	const allocations: number[] = [];
	try {
		const pointer = allocateBytes(
			module,
			result.length * Float64Array.BYTES_PER_ELEMENT,
			allocations
		);
		if (!copy(pointer)) throw new Error('LIBSVM returned incomplete model state.');
		result.set(copyF64(module, pointer, result.length));
	} finally {
		freeAllocations(module, allocations);
	}
}

function validateModelState(state: SVMModelState): void {
	if (!state || typeof state !== 'object')
		throw new Error('Serialized SVM model state is malformed.');
	if (!state.options || typeof state.options !== 'object')
		throw new Error('Serialized SVM model options are malformed.');
	if (
		!(state.supportVectors instanceof Float64Array) ||
		!(state.dualCoefficients instanceof Float64Array) ||
		!Array.isArray(state.coefficientShape) ||
		!(state.rho instanceof Float64Array) ||
		!(state.modelLabels instanceof Float64Array) ||
		!(state.nSupport instanceof Uint32Array) ||
		!(state.probabilityA instanceof Float64Array) ||
		!(state.probabilityB instanceof Float64Array) ||
		(state.kind === 'svc' && !Array.isArray(state.classLabels))
	)
		throw new Error('Serialized SVM model state is malformed.');
	validateModelOptions(state.kind, state.options);
	const supportCount = state.supportVectors.length / state.featureCount;
	const classifier = state.kind === 'svc';
	const classCount = classifier ? (state.classLabels?.length ?? 0) : 0;
	const expectedDecisionCount = classifier ? (classCount * (classCount - 1)) / 2 : 1;
	const probabilityEnabled = classifier && (state.options as SVCOptions).probability === true;
	const finite = (values: Float64Array): boolean => Array.from(values).every(Number.isFinite);
	if (
		state.version !== 1 ||
		(state.kind !== 'svc' && state.kind !== 'svr') ||
		!Number.isInteger(state.featureCount) ||
		state.featureCount < 1 ||
		!Number.isFinite(state.resolvedGamma) ||
		state.resolvedGamma < 0 ||
		!(state.supportVectors instanceof Float64Array) ||
		!(state.dualCoefficients instanceof Float64Array) ||
		!Array.isArray(state.coefficientShape) ||
		!(state.rho instanceof Float64Array) ||
		!(state.modelLabels instanceof Float64Array) ||
		!(state.nSupport instanceof Uint32Array) ||
		!(state.probabilityA instanceof Float64Array) ||
		!(state.probabilityB instanceof Float64Array) ||
		!Number.isInteger(supportCount) ||
		(classifier ? supportCount < 1 : supportCount < 0) ||
		state.coefficientShape.length !== 2 ||
		!Number.isInteger(state.coefficientShape[0]) ||
		!Number.isInteger(state.coefficientShape[1]) ||
		state.dualCoefficients.length !== state.coefficientShape[0] * state.coefficientShape[1] ||
		state.coefficientShape[1] !== supportCount ||
		state.coefficientShape[0] !== (classifier ? classCount - 1 : 1) ||
		state.rho.length !== expectedDecisionCount ||
		state.modelLabels.length !== classCount ||
		state.nSupport.length !== classCount ||
		(classifier && (classCount < 2 || new Set(state.classLabels).size !== classCount)) ||
		(classifier &&
			state.classLabels!.some(
				(label) =>
					typeof label !== 'string' &&
					typeof label !== 'boolean' &&
					(typeof label !== 'number' || !Number.isFinite(label))
			)) ||
		(!classifier && state.classLabels !== undefined) ||
		state.probabilityA.length !== (probabilityEnabled ? expectedDecisionCount : 0) ||
		state.probabilityB.length !== (probabilityEnabled ? expectedDecisionCount : 0) ||
		(classifier &&
			Array.from(state.nSupport).reduce((sum, count) => sum + count, 0) !== supportCount) ||
		!finite(state.supportVectors) ||
		!finite(state.dualCoefficients) ||
		!finite(state.rho) ||
		!finite(state.modelLabels) ||
		!finite(state.probabilityA) ||
		!finite(state.probabilityB)
	)
		throw new Error('Serialized SVM model state is malformed.');
	if (
		classifier &&
		(Array.from(state.modelLabels).some(
			(label) => !Number.isInteger(label) || label < 0 || label >= classCount
		) ||
			new Set(state.modelLabels).size !== classCount)
	)
		throw new Error('Serialized SVC model labels are malformed.');
}

function validateModelOptions(kind: 'svc' | 'svr', options: SVCOptions | SVROptions): void {
	const C = options.C ?? 1;
	const degree = options.degree ?? 3;
	const coef0 = options.coef0 ?? 0;
	const tolerance = options.tol ?? 1e-3;
	const gamma = options.gamma ?? 'scale';
	if (
		!Number.isFinite(C) ||
		C <= 0 ||
		!Number.isInteger(degree) ||
		degree < 0 ||
		!Number.isFinite(coef0) ||
		!Number.isFinite(tolerance) ||
		tolerance <= 0 ||
		!['linear', 'poly', 'rbf', 'sigmoid'].includes(options.kernel ?? 'rbf') ||
		(typeof gamma === 'number' && (!Number.isFinite(gamma) || gamma < 0)) ||
		(typeof gamma === 'string' && gamma !== 'scale' && gamma !== 'auto')
	)
		throw new Error('Serialized SVM model options are malformed.');
	if (kind === 'svr') {
		const epsilon = (options as SVROptions).epsilon ?? 0.1;
		if (!Number.isFinite(epsilon) || epsilon < 0)
			throw new Error('Serialized SVR epsilon is malformed.');
	} else {
		const svcOptions = options as SVCOptions;
		if (svcOptions.probability !== undefined && typeof svcOptions.probability !== 'boolean')
			throw new Error('Serialized SVC probability option is malformed.');
		if (
			svcOptions.classWeight !== undefined &&
			svcOptions.classWeight !== null &&
			svcOptions.classWeight !== 'balanced'
		) {
			if (typeof svcOptions.classWeight !== 'object' || Array.isArray(svcOptions.classWeight))
				throw new Error('Serialized SVC class weights are malformed.');
			for (const weight of Object.values(svcOptions.classWeight))
				if (!Number.isFinite(weight) || weight <= 0)
					throw new Error('Serialized SVC class weights are malformed.');
		}
	}
}

function kernelCode(kernel: SVMKernel): number {
	switch (kernel) {
		case 'linear':
			return 0;
		case 'poly':
			return 1;
		case 'rbf':
			return 2;
		case 'sigmoid':
			return 3;
	}
}

function allocateF64(
	module: EmscriptenModule,
	values: Float64Array,
	allocations: number[]
): number {
	const pointer = allocateBytes(module, values.byteLength, allocations);
	if (values.length > 0) module.HEAPF64.set(values, pointer / Float64Array.BYTES_PER_ELEMENT);
	return pointer;
}

function allocateI32(module: EmscriptenModule, values: Int32Array, allocations: number[]): number {
	const pointer = allocateBytes(module, values.byteLength, allocations);
	if (values.length > 0) module.HEAP32.set(values, pointer / Int32Array.BYTES_PER_ELEMENT);
	return pointer;
}

function allocateBytes(module: EmscriptenModule, bytes: number, allocations: number[]): number {
	if (bytes === 0) return 0;
	const pointer = module._malloc(bytes);
	if (!pointer) throw new Error('Out of memory: unable to allocate LIBSVM WebAssembly memory.');
	allocations.push(pointer);
	return pointer;
}

function freeAllocations(module: EmscriptenModule, allocations: number[]): void {
	for (let index = allocations.length - 1; index >= 0; index -= 1)
		module._free(allocations[index]!);
}

function copyF64(module: EmscriptenModule, pointer: number, length: number): Float64Array {
	if (length === 0) return new Float64Array();
	return module.HEAPF64.slice(
		pointer / Float64Array.BYTES_PER_ELEMENT,
		pointer / Float64Array.BYTES_PER_ELEMENT + length
	);
}

function readLastError(module: EmscriptenModule): string {
	const pointer = module._webml_svm_last_error();
	if (!pointer) return 'LIBSVM failed to train the model.';
	let end = pointer;
	while (module.HEAPU8[end] !== 0) end += 1;
	return new TextDecoder().decode(module.HEAPU8.subarray(pointer, end));
}

function getModuleSync(): EmscriptenModule {
	const module = loadedModule;
	if (!module)
		throw new Error(
			'LIBSVM WebAssembly is not initialized. Call and await initializeSvmWasm() first.'
		);
	return module;
}

let loadedModule: EmscriptenModule | undefined;

async function getModule(): Promise<EmscriptenModule> {
	if (!modulePromise) {
		const wasmUrl = new URL('./wasm/libsvm.js', import.meta.url);
		const pending = import(wasmUrl.href).then(async (loaded: { default: ModuleFactory }) => {
			const module = await loaded.default({
				locateFile: (path) => new URL(path, wasmUrl).href
			});
			if (module._webml_svm_version() !== 337)
				throw new Error('The packaged LIBSVM module is not version 3.37.');
			assertSvmBridgeAbi(module);
			loadedModule = module;
			return module;
		});
		modulePromise = pending;
		void pending.catch(() => {
			if (modulePromise === pending) modulePromise = undefined;
		});
	}
	return modulePromise;
}
