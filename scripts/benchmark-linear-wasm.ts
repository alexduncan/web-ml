import { add, array, matvec, reshape } from 'numpy-ts/core';
import { executeLinearTypeScriptTask } from '../src/training/worker-compute';
import type { WorkerTask } from '../src/training/worker-protocol';
import {
	executeLinearRegressionWasmTask,
	initializeLinearRegressionWasm,
	linearRegressionWasmMemoryBytes,
	predictLinearRegressionWasm
} from '../src/models/linear/linear-regression-wasm';

await initializeLinearRegressionWasm(
	new URL('../src/models/linear/wasm/linear-regression.v2.wasm', import.meta.url)
);

const rows = Number(Bun.env.WEB_ML_BENCH_ROWS ?? 10_000);
const columns = Number(Bun.env.WEB_ML_BENCH_COLUMNS ?? 16);
const features = new Float64Array(rows * columns);
const targets = new Float64Array(rows);
const weights = new Float64Array(columns);
for (let row = 0; row < rows; row += 1) {
	for (let column = 0; column < columns; column += 1)
		features[row * columns + column] = Math.sin((row + 1) * (column + 3) * 0.001);
	targets[row] = Math.cos(row * 0.002);
}
for (let column = 0; column < columns; column += 1) weights[column] = column / columns;
const referenceFeatures = reshape(array(features), [rows, columns]);
const referenceWeights = array(weights);
const qrPartialTask = {
	kind: 'linear-qr-partial' as const,
	features,
	targets,
	rows,
	columns,
	fitIntercept: true
};
const qrSolveTask = {
	kind: 'linear-qr-solve' as const,
	partials: [executeLinearRegressionWasmTask(qrPartialTask)!],
	rows,
	columns,
	fitIntercept: true,
	regularization: 0,
	unregularizedFeatures: new Uint32Array(),
	rankTolerance: Number.EPSILON * Math.max(rows, columns + 1)
};
const gradientTask = {
	kind: 'linear-gradient' as const,
	features,
	targets,
	rows,
	columns,
	totalRows: rows,
	weights,
	bias: 0.25
};
const gradientPartial = executeLinearRegressionWasmTask(gradientTask)!;
const optimizerTask = {
	kind: 'optimizer-update' as const,
	state: Float64Array.from([...weights, 0.25]),
	partials: [gradientPartial],
	parameterCount: columns + 1,
	learningRate: 0.01,
	lossDivisor: rows,
	l1Rate: 0,
	l2Rate: 0,
	unregularizedParameters: Uint32Array.from([columns])
};

for (let warmup = 0; warmup < 3; warmup += 1) {
	benchmarkLeastSquares(executeLinearTypeScriptTask, qrPartialTask, qrSolveTask);
	benchmarkLeastSquares(executeLinearRegressionWasmTask, qrPartialTask, qrSolveTask);
	executeLinearTypeScriptTask(gradientTask);
	executeLinearRegressionWasmTask(gradientTask);
	executeLinearTypeScriptTask(optimizerTask);
	executeLinearRegressionWasmTask(optimizerTask);
}

const repetitions = 7;
const tsLeastSquares = medianRuntime(
	() => benchmarkLeastSquares(executeLinearTypeScriptTask, qrPartialTask, qrSolveTask),
	repetitions
);
const wasmLeastSquares = medianRuntime(
	() => benchmarkLeastSquares(executeLinearRegressionWasmTask, qrPartialTask, qrSolveTask),
	repetitions
);
const tsGradient = medianRuntime(() => executeLinearTypeScriptTask(gradientTask), repetitions);
const wasmGradient = medianRuntime(
	() => executeLinearRegressionWasmTask(gradientTask),
	repetitions
);
const tsUpdate = medianRuntime(() => executeLinearTypeScriptTask(optimizerTask), repetitions);
const wasmUpdate = medianRuntime(() => executeLinearRegressionWasmTask(optimizerTask), repetitions);
const tsPrediction = medianRuntime(
	() => add(matvec(referenceFeatures, referenceWeights), 0.25),
	repetitions
);
const wasmPrediction = medianRuntime(
	() => predictLinearRegressionWasm(features, weights, rows, columns, 0.25),
	repetitions
);
const transfer = medianTransferRuntime(features, targets, repetitions);
const knownPeakBytes = estimateWasmLeastSquaresPeakBytes(rows, columns, qrPartialTask.fitIntercept);

console.info(`Rows: ${rows}; features: ${columns}; median over ${repetitions} runs.`);
console.info(
	`QR least squares: TypeScript ${tsLeastSquares.toFixed(2)} ms; Zig/WASM ${wasmLeastSquares.toFixed(2)} ms; speedup ${(tsLeastSquares / wasmLeastSquares).toFixed(2)}x.`
);
console.info(
	`SGD gradient: TypeScript ${tsGradient.toFixed(2)} ms; Zig/WASM ${wasmGradient.toFixed(2)} ms; speedup ${(tsGradient / wasmGradient).toFixed(2)}x.`
);
console.info(
	`Optimizer update: TypeScript ${tsUpdate.toFixed(2)} ms; Zig/WASM ${wasmUpdate.toFixed(2)} ms; speedup ${(tsUpdate / wasmUpdate).toFixed(2)}x.`
);
console.info(
	`Prediction kernel: TypeScript ${tsPrediction.toFixed(2)} ms; Zig/WASM ${wasmPrediction.toFixed(2)} ms; speedup ${(tsPrediction / wasmPrediction).toFixed(2)}x.`
);
console.info(
	`Structured-clone transfer estimate: ${transfer.toFixed(2)} ms for ${(features.byteLength + targets.byteLength).toLocaleString()} input bytes.`
);
console.info(
	`Known WASM least-squares temporary-buffer peak: ${formatBytes(knownPeakBytes)} (excludes WASM page slack and TypeScript provider internals).`
);
console.info(
	`WASM linear-memory high-water after benchmark: ${formatBytes(linearRegressionWasmMemoryBytes() ?? 0)}.`
);
console.info(
	`Linear worker JavaScript: ${formatBytes(await Bun.file('dist/training-worker-linear.js').size)}.`
);
console.info(
	`LinearRegression WASM: ${formatBytes(await Bun.file('dist/wasm/linear-regression.v2.wasm').size)}.`
);

/**
 * Measure QR factorization and solution as one OLS operation.
 *
 * @param execute - Selected provider for LinearRegression tasks.
 * @param partialTask - Dense row block to factor.
 * @param solveTask - Solver options and task shape.
 * @returns The fitted parameter buffer so the operation cannot be elided.
 * @throws {Error} If the selected provider does not support either task.
 * @example
 * ```ts
 * const result = benchmarkLeastSquares(executeLinearTypeScriptTask, partialTask, solveTask);
 * ```
 */
function benchmarkLeastSquares(
	execute: (
		task: Extract<WorkerTask, { kind: 'linear-qr-partial' | 'linear-qr-solve' }>
	) => Float64Array | undefined,
	partialTask: Extract<WorkerTask, { kind: 'linear-qr-partial' }>,
	solveTask: Extract<WorkerTask, { kind: 'linear-qr-solve' }>
): Float64Array {
	const partial = execute(partialTask);
	if (!partial) throw new Error('The benchmark provider did not return QR partials.');
	const solution = execute({ ...solveTask, partials: [partial] });
	if (!solution) throw new Error('The benchmark provider did not return a QR solution.');
	return solution;
}

/**
 * Return the median duration of repeated synchronous backend calls.
 *
 * @param operation - Backend task to run once per sample.
 * @param repetitions - Number of duration samples to collect.
 * @returns Median elapsed time in milliseconds.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const milliseconds = medianRuntime(() => runKernel(), 7);
 * ```
 */
function medianRuntime(operation: () => unknown, repetitions: number): number {
	const samples = Array.from({ length: repetitions }, () => {
		const startedAt = performance.now();
		operation();
		return performance.now() - startedAt;
	}).sort((left, right) => left - right);
	return samples[Math.floor(samples.length / 2)]!;
}

/**
 * Estimate typed-buffer handoff cost with transferable structured cloning.
 *
 * @param featureValues - Caller-owned contiguous feature buffer.
 * @param targetValues - Caller-owned contiguous target buffer.
 * @param repetitions - Number of transfer samples to collect.
 * @returns Median synchronous clone-and-transfer time in milliseconds.
 * @throws {Error} If structured cloning is unavailable in the runtime.
 * @example
 * ```ts
 * const milliseconds = medianTransferRuntime(features, targets, 7);
 * ```
 */
function medianTransferRuntime(
	featureValues: Float64Array,
	targetValues: Float64Array,
	repetitions: number
): number {
	if (typeof structuredClone !== 'function')
		throw new Error('Transfer benchmark requires structuredClone support.');
	const samples = Array.from({ length: repetitions }, () => {
		const transferredFeatures = featureValues.slice();
		const transferredTargets = targetValues.slice();
		const startedAt = performance.now();
		structuredClone(
			{ features: transferredFeatures, targets: transferredTargets },
			{ transfer: [transferredFeatures.buffer, transferredTargets.buffer] }
		);
		return performance.now() - startedAt;
	}).sort((left, right) => left - right);
	return samples[Math.floor(samples.length / 2)]!;
}

/**
 * Estimate the peak visible buffers used by the adapter for one QR partial and solve.
 *
 * @param rows - Number of rows in the dense design.
 * @param columns - Number of feature columns.
 * @param fitIntercept - Whether the design includes a synthetic intercept column.
 * @returns Bytes for source arrays, packed WASM buffers, scratch, and copied results.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const bytes = estimateWasmLeastSquaresPeakBytes(100, 4, true);
 * ```
 */
function estimateWasmLeastSquaresPeakBytes(
	rows: number,
	columns: number,
	fitIntercept: boolean
): number {
	const designColumns = columns + Number(fitIntercept);
	const inputBytes = (rows * columns + rows) * Float64Array.BYTES_PER_ELEMENT;
	const partialOutputLength = designColumns * designColumns + designColumns + 1;
	const partialScratchLength = rows * designColumns + 2 * rows;
	const partialAllocation =
		align8(rows * columns * 8) +
		align8(rows * 8) +
		align8(partialScratchLength * 8) +
		partialOutputLength * 8;
	const solveRows = designColumns;
	const solveScratchLength = solveRows * designColumns + 2 * solveRows + designColumns;
	const solveOutputLength = columns + 3;
	const solvePartialBytes = partialOutputLength * 8;
	const solveAllocation =
		align8(solvePartialBytes) +
		align8(0) +
		align8(solveScratchLength * 8) +
		align8(designColumns * Uint32Array.BYTES_PER_ELEMENT) +
		solveOutputLength * 8;
	const partialPhasePeak = inputBytes + partialAllocation + partialOutputLength * 8;
	const solvePhasePeak =
		inputBytes +
		solvePartialBytes +
		solvePartialBytes +
		solveAllocation +
		solveOutputLength * 8;
	return Math.max(partialPhasePeak, solvePhasePeak);
}

/**
 * Round a byte count to an eight-byte boundary.
 *
 * @param bytes - Non-negative byte count.
 * @returns The next eight-byte aligned count.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const aligned = align8(9);
 * ```
 */
function align8(bytes: number): number {
	return (bytes + 7) & ~7;
}

/**
 * Format a byte count for benchmark output.
 *
 * @param bytes - Number of bytes.
 * @returns A concise binary-unit string.
 * @throws This function does not throw.
 * @example
 * ```ts
 * const label = formatBytes(1024);
 * ```
 */
function formatBytes(bytes: number): string {
	if (bytes < 1024) return `${bytes} B`;
	if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(2)} KiB`;
	return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}
