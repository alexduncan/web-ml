import { afterEach, beforeEach, spyOn } from 'bun:test';
import { ArrayDatasetProvider } from '../src/training/DatasetProvider';
import * as trainingClientModule from '../src/training/training-client';
import {
	encodeTabularFeatures,
	type TabularColumn,
	type TabularColumnInput,
	type TabularRows
} from '../src/training/tabular-preprocessing';
import type { DatasetProvider, TrainingBatch, TrainingData } from '../src/training/types';
import type { ClassificationLabel } from '../src/types';

export type SourceKind = 'batches' | 'provider' | 'legacy';

/** Legacy default fit used to detect any change in feature bits or snapshot format. */
export const tabularDefaultsGolden = {
	rows: [
		[0, 'b'],
		[2, 'a'],
		[null, null]
	] as TabularRows,
	columns: [
		{ name: 'value', kind: 'numeric' },
		{ name: 'colour', kind: 'categorical', categories: ['b', 'a', 'unused'] }
	] as const,
	names: ['["value"]', '["colour","a"]', '["colour","b"]'],
	plainBits: [
		0n,
		0n,
		0x3ff0000000000000n,
		0x4000000000000000n,
		0x3ff0000000000000n,
		0n,
		0x3ff0000000000000n,
		0x3ff0000000000000n,
		0n
	],
	standardBits: [
		0xbff3988e1409212en,
		0n,
		0x3ff0000000000000n,
		0x3ff3988e1409212en,
		0x3ff0000000000000n,
		0n,
		0n,
		0x3ff0000000000000n,
		0n
	],
	plainState: {
		version: 1,
		standardize: false,
		columns: [
			{ kind: 'numeric', name: 'value', mean: 1, scale: 1 },
			{ kind: 'categorical', name: 'colour', mode: 'a', categories: ['a', 'b'] }
		]
	},
	standardState: {
		version: 1,
		standardize: true,
		columns: [
			{ kind: 'numeric', name: 'value', mean: 1, scale: 0.816496580927726 },
			{ kind: 'categorical', name: 'colour', mode: 'a', categories: ['a', 'b'] }
		]
	}
};

/** Raw source of tabular rows plus the transport columns that describe it. */
export interface RawSource {
	readonly columns: readonly TabularColumn[];
	readonly features: Float64Array;
	readonly rows: number;
	/** Build a fresh single-use source of the requested kind. */
	make(kind?: SourceKind, targets?: readonly number[]): TrainingData | DatasetProvider;
	/** Counts how many times a source built by this object was consumed. */
	readonly reads: { count: number };
}

/**
 * Pack raw rows with the transport dictionaries and expose them as single-use sources.
 *
 * @param rows - Raw rows in source column order.
 * @param columns - Source columns, optionally carrying shared transport dictionaries.
 * @param targets - Encoded targets, when the algorithm is supervised.
 * @returns A source factory with the encoded transport columns.
 */
export function rawSource(
	rows: TabularRows,
	columns: readonly TabularColumnInput[],
	targets?: readonly number[]
): RawSource {
	const encoded = encodeTabularFeatures(rows, columns);
	const reads = { count: 0 };
	const featureCount = columns.length;
	const make = (kind: SourceKind = 'batches', override?: readonly number[]) => {
		const sourceTargets = override ?? targets;
		const targetCount = sourceTargets ? 1 : 0;
		if (kind === 'provider') {
			const inner = new ArrayDatasetProvider(
				rows.length,
				featureCount,
				targetCount,
				Float64Array.from(encoded.features),
				sourceTargets ? Float64Array.from(sourceTargets) : undefined
			);
			const provider: DatasetProvider = {
				sampleCount: inner.sampleCount,
				featureCount: inner.featureCount,
				targetCount: inner.targetCount,
				load: (...args) => {
					reads.count += 1;
					return inner.load(...args);
				}
			};
			return provider;
		}
		const batch = (): TrainingBatch => ({
			rowCount: rows.length,
			features: Float64Array.from(encoded.features),
			...(sourceTargets ? { targets: Float64Array.from(sourceTargets) } : {})
		});
		const data: TrainingData = {
			sampleCount: rows.length,
			featureCount,
			targetCount,
			get batches(): AsyncIterable<TrainingBatch> {
				reads.count += 1;
				return (async function* () {
					yield batch();
				})();
			}
		};
		return data;
	};
	return { columns: encoded.columns, features: encoded.features, rows: rows.length, make, reads };
}

function sortLabels(labels: ClassificationLabel[]): ClassificationLabel[] {
	const rank = (value: ClassificationLabel) =>
		typeof value === 'boolean' ? 0 : typeof value === 'number' ? 1 : 2;
	return labels.sort((a, b) =>
		rank(a) !== rank(b) ? rank(a) - rank(b) : a < b ? -1 : a > b ? 1 : 0
	);
}

/**
 * Independent oracle for the fit and apply rules: mean or mode imputation, optional population
 * standardisation, and one indicator column per observed category in the portable order.
 *
 * @param fitRows - Rows used to learn the statistics.
 * @param applyRows - Rows to transform with that state.
 * @param columns - Source columns (kinds and names).
 * @param standardize - Whether numeric columns are centred and scaled.
 * @returns Names and the transformed apply rows as plain arrays.
 */
export function referenceEncoding(
	fitRows: TabularRows,
	applyRows: TabularRows,
	columns: readonly { readonly name: string; readonly kind: 'numeric' | 'categorical' }[],
	standardize = false
): { names: string[]; matrix: number[][] } {
	const names: string[] = [];
	const encoders: ((row: readonly (ClassificationLabel | null)[]) => number[])[] = [];
	columns.forEach((column, index) => {
		const observed = fitRows
			.map((row) => row[index])
			.filter(
				(value): value is ClassificationLabel => value !== null && !Number.isNaN(value)
			);
		if (column.kind === 'numeric') {
			const values = observed as number[];
			const mean = values.reduce((a, b) => a + b, 0) / values.length;
			const imputed = fitRows.map((row) => {
				const value = row[index];
				return value === null || Number.isNaN(value) ? mean : (value as number);
			});
			const variance = imputed.reduce((a, b) => a + (b - mean) ** 2, 0) / imputed.length;
			const scale = standardize && variance > 0 ? Math.sqrt(variance) : 1;
			names.push(JSON.stringify([column.name]));
			encoders.push((row) => {
				const value = row[index];
				const filled = value === null || Number.isNaN(value) ? mean : (value as number);
				return [standardize ? (filled - mean) / scale : filled];
			});
			return;
		}
		const vocabulary = sortLabels([...new Set(observed)]);
		const counts = new Map<ClassificationLabel, number>();
		for (const value of observed) counts.set(value, (counts.get(value) ?? 0) + 1);
		let mode = vocabulary[0]!;
		for (const label of vocabulary) if (counts.get(label)! > counts.get(mode)!) mode = label;
		for (const label of vocabulary) names.push(JSON.stringify([column.name, label]));
		encoders.push((row) => {
			const value = row[index];
			const chosen = value === null ? mode : value;
			return vocabulary.map((label) => (label === chosen ? 1 : 0));
		});
	});
	return { names, matrix: applyRows.map((row) => encoders.flatMap((encode) => encode(row))) };
}

/** Counts of compute-worker activity observed while recording. */
export interface ComputeDispatchLog {
	/** Compute workers started (training-worker-* modules). */
	workers: number;
	/** Candidate or PCA tasks posted to any compute worker. */
	executes: number;
}

/**
 * Wrap the global `Worker` so every compute worker start and `execute` task is counted.
 *
 * @returns The live log and a function that restores the previous constructor.
 */
export function recordComputeDispatch(): { readonly log: ComputeDispatchLog; restore(): void } {
	const previous = globalThis.Worker;
	const log: ComputeDispatchLog = { workers: 0, executes: 0 };
	const recording = function (this: unknown, url: string | URL, options?: WorkerOptions): Worker {
		const worker = new previous(url, options);
		if (String(url).includes('training-worker-')) {
			log.workers += 1;
			const post = worker.postMessage.bind(worker) as (
				message: unknown,
				transfer?: Transferable[]
			) => void;
			worker.postMessage = ((message: unknown, transfer?: Transferable[]) => {
				if ((message as { type?: unknown } | null)?.type === 'execute') log.executes += 1;
				post(message, transfer);
			}) as Worker['postMessage'];
		}
		return worker;
	} as unknown as typeof Worker;
	globalThis.Worker = recording;
	return {
		log,
		restore: () => {
			globalThis.Worker = previous;
		}
	};
}

/** Counts compute worker construction, first termination and peak live workers. */
export function recordComputeWorkerLifecycle(): {
	readonly log: { constructed: number; terminated: number; peakLive: number };
	restore(): void;
} {
	const previous = globalThis.Worker;
	const log = { constructed: 0, terminated: 0, peakLive: 0 };
	let live = 0;
	const recording = function (this: unknown, url: string | URL, options?: WorkerOptions): Worker {
		const worker = new previous(url, options);
		if (String(url).includes('training-worker-')) {
			log.constructed++;
			live++;
			log.peakLive = Math.max(log.peakLive, live);
			const terminate = worker.terminate.bind(worker);
			let terminated = false;
			worker.terminate = () => {
				if (!terminated) {
					terminated = true;
					log.terminated++;
					live--;
				}
				terminate();
			};
		}
		return worker;
	} as unknown as typeof Worker;
	globalThis.Worker = recording;
	return {
		log,
		restore: () => {
			globalThis.Worker = previous;
		}
	};
}

/**
 * Register hooks that record compute-worker dispatch around every test of the enclosing suite.
 *
 * @returns A function that reads the current test's log.
 */
export function trackComputeDispatch(): () => ComputeDispatchLog {
	let active: ReturnType<typeof recordComputeDispatch> | undefined;
	beforeEach(() => {
		active = recordComputeDispatch();
	});
	afterEach(() => {
		active?.restore();
		active = undefined;
	});
	return () => active!.log;
}

/**
 * Record every `TrainingClient.train` call made by clients created after this call (for
 * example by `createTuner` or the cross-validation APIs), forwarding each to the real client.
 *
 * @param inspect - Optional callback that sees each successful result, in call order, before the
 * caller that requested it can use or dispose it.
 * @returns The live call count and a function that removes the spy.
 */
export function recordTrainCalls(inspect?: (index: number, result: unknown) => void): {
	readonly calls: { train: number };
	restore(): void;
} {
	const calls = { train: 0 };
	const original = trainingClientModule.createTrainingClient;
	const spy = spyOn(trainingClientModule, 'createTrainingClient').mockImplementation(
		(...args: Parameters<typeof original>) => {
			const client = original(...args);
			return {
				...client,
				train: ((...trainArgs: Parameters<typeof client.train>) => {
					const index = calls.train;
					calls.train += 1;
					const run = client.train(...trainArgs);
					if (!inspect) return run;
					return {
						...run,
						result: run.result.then((result) => (inspect(index, result), result))
					};
				}) as typeof client.train
			};
		}
	);
	return { calls, restore: () => spy.mockRestore() };
}
