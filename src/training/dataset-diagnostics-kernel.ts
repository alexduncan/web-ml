import { TrainingError } from './errors';
import { MAX_DIAGNOSTIC_CLASSES } from '../metrics/diagnostics';
import { INPUT_SCALE_SENSITIVITY } from './input-scale-sensitivity';
import { resolveInputScaleSensitivity } from './input-scale-sensitivity';
import { assertTabularOptions, resolveTabularOptions } from './tabular-preprocessing';
import type { FittedTabularPreprocessor } from './tabular-preprocessing';
import { checkStratifiedPartition, foldCountIssue } from './partition-feasibility';
import {
	CROSS_VALIDATION_ALGORITHMS,
	HOLDOUT_ALGORITHMS,
	NESTED_CV_ALGORITHMS,
	PCA_PIPELINE_ESTIMATOR_ALGORITHMS,
	isClassifier,
	type NestedCVAlgorithm
} from './supervised-algorithms';
import type {
	DatasetDiagnosticsLimits,
	DatasetDiagnosticsRequest,
	DatasetDiagnosticsThresholds,
	DatasetDiagnostics,
	DatasetColumnSummary,
	DatasetExcludedColumn,
	DatasetFinding,
	DatasetFindingCode,
	DatasetClassBalance
} from './dataset-diagnostics-types';
import type { StratifiedPartitionIssue, StratifiedPartitionRequest } from './partition-feasibility';

const DEFAULT_THRESHOLDS: Required<DatasetDiagnosticsThresholds> = {
	scaleRatio: 10,
	correlation: 0.8,
	vif: 5,
	dimensionalityRatio: 0.5,
	minEventsPerVariable: 10,
	imbalanceRatio: 3,
	rareLevelMinFrequency: 5,
	oneHotWidth: 20,
	highMissingRate: 0.5
};
const DEFAULT_LIMITS: Required<DatasetDiagnosticsLimits> = {
	maxCorrelationColumns: 200,
	maxVifColumns: 50
};
const invalid = (message: string): never => {
	throw new TrainingError('invalid-request', message);
};
function object(value: unknown, name: string): Record<string, unknown> {
	if (typeof value !== 'object' || value === null || Array.isArray(value))
		invalid(`${name} must be an object.`);
	return value as Record<string, unknown>;
}
function closed(value: Record<string, unknown>, keys: readonly string[], name: string): void {
	if (Object.keys(value).some((key) => !keys.includes(key)))
		invalid(`${name} has an unknown field.`);
}

/** @internal */
export interface ResolvedDatasetDiagnosticsRequest {
	readonly request: DatasetDiagnosticsRequest;
	readonly thresholds: Readonly<Required<DatasetDiagnosticsThresholds>>;
	readonly limits: Readonly<Required<DatasetDiagnosticsLimits>>;
	readonly preprocessing: ReturnType<typeof resolveTabularOptions> | null;
	readonly stratified: boolean | null;
	readonly usesTargets: boolean;
}

/** Validate diagnostics metadata without reading dataset rows. @internal */
export function resolveDatasetDiagnosticsRequest(
	request: DatasetDiagnosticsRequest
): ResolvedDatasetDiagnosticsRequest {
	const root = object(request, 'request');
	closed(
		root,
		['data', 'preprocessing', 'classLabels', 'model', 'partition', 'thresholds', 'limits'],
		'request'
	);
	const data = object(root.data, 'data');
	for (const k of ['sampleCount', 'featureCount'])
		if (!Number.isSafeInteger(data[k]) || (data[k] as number) < 1)
			invalid(`Invalid data ${k}.`);
	if (!Number.isSafeInteger(data.targetCount) || (data.targetCount as number) < 0)
		invalid('Invalid data targetCount.');
	let preprocessing: ReturnType<typeof resolveTabularOptions> | null = null;
	if (request.preprocessing !== undefined) {
		assertTabularOptions(request.preprocessing, request.data.featureCount);
		preprocessing = resolveTabularOptions(request.preprocessing);
	}
	let classifier = false;
	if (request.model !== undefined) {
		const model = object(request.model, 'model');
		if (
			typeof model.algorithm !== 'string' ||
			!Object.hasOwn(INPUT_SCALE_SENSITIVITY, model.algorithm)
		)
			invalid('Invalid model algorithm.');
		const algorithm = model.algorithm as string;
		let estimator: Record<string, unknown> | undefined;
		if (algorithm === 'pca-pipeline' && model.estimator !== undefined) {
			estimator = object(model.estimator, 'model.estimator');
			if (
				!(PCA_PIPELINE_ESTIMATOR_ALGORITHMS as readonly unknown[]).includes(
					estimator.algorithm
				)
			)
				invalid('Invalid pipeline estimator.');
		}
		const options = algorithm === 'pca-pipeline' ? model.pcaOptions : model.options;
		if (options !== undefined) {
			const opts = object(options, 'model options');
			if (algorithm === 'linear-regression' || algorithm === 'polynomial-regression') {
				if (
					opts.solver !== undefined &&
					(typeof opts.solver !== 'string' ||
						!['ols', 'sgd', 'adam'].includes(opts.solver))
				)
					invalid('Invalid solver.');
				if (
					opts.penalty !== undefined &&
					(typeof opts.penalty !== 'string' || !['none', 'l2'].includes(opts.penalty))
				)
					invalid('Invalid penalty.');
			}
			if (algorithm === 'pca' || algorithm === 'pca-pipeline') {
				if (opts.scale !== undefined && typeof opts.scale !== 'boolean')
					invalid('Invalid PCA scale.');
				if (opts.center !== undefined && typeof opts.center !== 'boolean')
					invalid('Invalid PCA center.');
				if (opts.scale === true && opts.center === false)
					invalid('PCA scaling requires centering.');
			}
		}
		classifier = isClassifier(
			algorithm as NestedCVAlgorithm,
			estimator?.algorithm as string | undefined
		);
	}
	if (request.classLabels !== undefined) {
		const labels = request.classLabels;
		if (
			!Array.isArray(labels) ||
			labels.length < 1 ||
			labels.length > MAX_DIAGNOSTIC_CLASSES ||
			Array.from(labels).some(
				(x) =>
					!(
						typeof x === 'string' ||
						typeof x === 'boolean' ||
						(typeof x === 'number' && Number.isFinite(x))
					)
			) ||
			new Set(labels).size !== labels.length
		)
			invalid('Invalid classLabels.');
		if (request.model !== undefined && !classifier)
			invalid('classLabels require a classifier.');
	}
	const usesTargets = classifier || request.classLabels !== undefined;
	if (usesTargets && data.targetCount !== 1) invalid('Classification requires targetCount one.');
	let stratified: boolean | null = null;
	if (request.partition !== undefined) {
		const partition = object(request.partition, 'partition');
		const model = request.model;
		if (!model) return invalid('Invalid partition or missing model.');
		if (
			typeof partition.kind !== 'string' ||
			!['k-fold', 'nested', 'holdout'].includes(partition.kind)
		)
			invalid('Invalid partition or missing model.');
		const algorithms =
			partition.kind === 'k-fold'
				? CROSS_VALIDATION_ALGORITHMS
				: partition.kind === 'nested'
					? NESTED_CV_ALGORITHMS
					: HOLDOUT_ALGORITHMS;
		if (!(algorithms as readonly string[]).includes(model.algorithm))
			invalid('Model does not support this partition.');
		if (model.algorithm === 'pca-pipeline' && !model.estimator)
			invalid('Partition requires a pipeline estimator.');
		stratified = partition.kind === 'holdout' || classifier;
	}
	const thresholds = {
		...DEFAULT_THRESHOLDS,
		...object(request.thresholds ?? {}, 'thresholds')
	} as Required<DatasetDiagnosticsThresholds>;
	closed(
		object(request.thresholds ?? {}, 'thresholds'),
		Object.keys(DEFAULT_THRESHOLDS),
		'thresholds'
	);
	const {
		scaleRatio,
		correlation,
		vif,
		dimensionalityRatio,
		minEventsPerVariable,
		imbalanceRatio,
		rareLevelMinFrequency,
		oneHotWidth,
		highMissingRate
	} = thresholds;
	if (!(
		Number.isFinite(scaleRatio) &&
		scaleRatio > 1 &&
		Number.isFinite(correlation) &&
		correlation > 0 &&
		correlation <= 1 &&
		Number.isFinite(vif) &&
		vif > 1 &&
		Number.isFinite(dimensionalityRatio) &&
		dimensionalityRatio > 0 &&
		dimensionalityRatio < 1 &&
		Number.isFinite(minEventsPerVariable) &&
		minEventsPerVariable > 0 &&
		Number.isFinite(imbalanceRatio) &&
		imbalanceRatio >= 1 &&
		Number.isFinite(rareLevelMinFrequency) &&
		rareLevelMinFrequency > 0 &&
		(rareLevelMinFrequency < 1 || Number.isSafeInteger(rareLevelMinFrequency)) &&
		Number.isSafeInteger(oneHotWidth) &&
		oneHotWidth >= 2 &&
		Number.isFinite(highMissingRate) &&
		highMissingRate > 0 &&
		highMissingRate <= 1
	))
		invalid('Invalid diagnostics thresholds.');
	const limits = {
		...DEFAULT_LIMITS,
		...object(request.limits ?? {}, 'limits')
	} as Required<DatasetDiagnosticsLimits>;
	closed(object(request.limits ?? {}, 'limits'), Object.keys(DEFAULT_LIMITS), 'limits');
	if (
		!Number.isSafeInteger(limits.maxCorrelationColumns) ||
		limits.maxCorrelationColumns < 2 ||
		!Number.isSafeInteger(limits.maxVifColumns) ||
		limits.maxVifColumns < 2
	)
		invalid('Invalid diagnostics limits.');
	return Object.freeze({
		request,
		thresholds: Object.freeze(thresholds),
		limits: Object.freeze(limits),
		preprocessing,
		stratified,
		usesTargets
	});
}

type Checkpoint = () => Promise<void>;
async function rows(n: number, checkpoint: Checkpoint, fn: (i: number) => void): Promise<void> {
	for (let start = 0; start < n; start += 2048) {
		await checkpoint();
		for (let i = start; i < Math.min(n, start + 2048); i++) fn(i);
	}
}
async function moments(
	values: Float64Array,
	checkpoint: Checkpoint
): Promise<{
	mean: number;
	sd: number;
	anchor: number;
	half: boolean;
	deltaScale: number;
	scaledMean: number;
	scaledSD: number;
}> {
	const anchor = values[0]!;
	let half = false;
	let deltaScale = 0;
	let maxAbs = 0;
	await rows(values.length, checkpoint, (i) => {
		maxAbs = Math.max(maxAbs, Math.abs(values[i]!));
		const delta = values[i]! - anchor;
		if (!Number.isFinite(delta)) half = true;
		else deltaScale = Math.max(deltaScale, Math.abs(delta));
	});
	if (half) {
		deltaScale = 0;
		await rows(values.length, checkpoint, (i) => {
			deltaScale = Math.max(deltaScale, Math.abs(values[i]! / 2 - anchor / 2));
		});
	}
	if (deltaScale === 0)
		return { mean: anchor, sd: 0, anchor, half, deltaScale, scaledMean: 0, scaledSD: 0 };
	let sum = 0;
	let compensation = 0;
	await rows(values.length, checkpoint, (i) => {
		const delta = half ? values[i]! / 2 - anchor / 2 : values[i]! - anchor;
		const term = delta / deltaScale - compensation;
		const next = sum + term;
		compensation = next - sum - term;
		sum = next;
	});
	const scaledMean = sum / values.length;
	let mean = anchor + scaledMean * deltaScale;
	if (maxAbs < 2.2250738585072014e-308) {
		// Division of individual subnormal values can round them to zero or
		// alter their sum. Their total cannot overflow at a typed-array length.
		let total = 0;
		let correction = 0;
		await rows(values.length, checkpoint, (i) => {
			const term = values[i]!;
			const next = total + term;
			correction +=
				Math.abs(total) >= Math.abs(term) ? total - next + term : term - next + total;
			total = next;
		});
		mean = (total + correction) / values.length;
	} else if (half || Math.abs(mean) < maxAbs / 2) {
		// An anchor-based mean can cancel large opposite-sign terms and lose a
		// small residual. Sum per-row contributions with compensation instead.
		let total = 0;
		let correction = 0;
		let tinyTotal = 0;
		await rows(values.length, checkpoint, (i) => {
			const term = values[i]! / values.length;
			if (term === 0 && values[i] !== 0) {
				tinyTotal += values[i]!;
				return;
			}
			const next = total + term;
			correction +=
				Math.abs(total) >= Math.abs(term) ? total - next + term : term - next + total;
			total = next;
		});
		mean = total + correction + tinyTotal / values.length;
	}
	let sq = 0;
	await rows(values.length, checkpoint, (i) => {
		const delta = half ? values[i]! / 2 - anchor / 2 : values[i]! - anchor;
		sq += (delta / deltaScale - scaledMean) ** 2;
	});
	const scaledSD = Math.sqrt(sq / values.length);
	const sd = half ? scaledSD * deltaScale * 2 : scaledSD * deltaScale;
	if (!Number.isFinite(mean) || !Number.isFinite(sd))
		throw new TrainingError('numerical-failure', 'Dataset statistics are not finite.');
	return { mean, sd, anchor, half, deltaScale, scaledMean, scaledSD };
}

function centredValue(value: number, stats: Awaited<ReturnType<typeof moments>>): number {
	const delta = stats.half ? value / 2 - stats.anchor / 2 : value - stats.anchor;
	return delta / stats.deltaScale - stats.scaledMean;
}
async function selectRows(
	values: Float64Array,
	indices: readonly number[],
	checkpoint: Checkpoint
): Promise<Float64Array> {
	const selected = new Float64Array(indices.length);
	await rows(indices.length, checkpoint, (i) => {
		selected[i] = values[indices[i]!]!;
	});
	return selected;
}
function quantile(sorted: Float64Array, fraction: number): number {
	const index = (sorted.length - 1) * fraction;
	const low = Math.floor(index),
		high = Math.ceil(index);
	const fractionAbove = index - low;
	const lower = sorted[low]!;
	const upper = sorted[high]!;
	if (lower === upper || fractionAbove === 0) return lower;
	// Scaling very small endpoints also protects subnormal differences between
	// normal endpoints from premature rounding during interpolation.
	const scale = Math.max(Math.abs(lower), Math.abs(upper)) < 2 ** -970 ? 2 ** 52 : 1;
	const scaledLower = lower * scale;
	const scaledUpper = upper * scale;
	const difference = scaledUpper - scaledLower;
	const interpolated = Number.isFinite(difference)
		? scaledLower + difference * fractionAbove
		: (scaledLower / 2 + (scaledUpper / 2 - scaledLower / 2) * fractionAbove) * 2;
	return interpolated / scale;
}

/** Sort in place without an additional row-sized buffer or an uninterruptible long loop. */
async function sortObserved(values: Float64Array, checkpoint: Checkpoint): Promise<void> {
	let operations = 0;
	const swap = (a: number, b: number) => {
		const value = values[a]!;
		values[a] = values[b]!;
		values[b] = value;
	};
	const sift = async (start: number, end: number) => {
		let root = start;
		while (root * 2 + 1 <= end) {
			if (++operations === 2048) {
				operations = 0;
				await checkpoint();
			}
			let child = root * 2 + 1;
			if (child + 1 <= end && values[child]! < values[child + 1]!) child++;
			if (values[root]! >= values[child]!) break;
			swap(root, child);
			root = child;
		}
	};
	await checkpoint();
	for (let start = Math.floor(values.length / 2) - 1; start >= 0; start--)
		await sift(start, values.length - 1);
	for (let end = values.length - 1; end > 0; end--) {
		if (++operations === 2048) {
			operations = 0;
			await checkpoint();
		}
		swap(0, end);
		await sift(0, end - 1);
	}
}
/** @internal */
export async function diagnosticVifs(
	matrix: Float64Array,
	k: number,
	checkpoint: Checkpoint
): Promise<Float64Array> {
	const result = new Float64Array(k);
	let operations = 0;
	await checkpoint();
	for (let target = 0; target < k; target++) {
		const others = Array.from({ length: k }, (_, i) => i).filter((i) => i !== target);
		const L = new Float64Array((k - 1) * (k - 1));
		const y = new Float64Array(k - 1);
		let explained = 0;
		for (let i = 0; i < others.length; i++) {
			for (let j = 0; j <= i; j++) {
				let value = matrix[others[i]! * k + others[j]!]!;
				for (let h = 0; h < j; h++) {
					if (++operations === 2048) {
						operations = 0;
						await checkpoint();
					}
					value -= L[i * (k - 1) + h]! * L[j * (k - 1) + h]!;
				}
				if (++operations === 2048) {
					operations = 0;
					await checkpoint();
				}
				if (i === j) L[i * (k - 1) + j] = value > 1e-10 ? Math.sqrt(value) : 0;
				else L[i * (k - 1) + j] = L[j * (k - 1) + j]! > 0 ? value / L[j * (k - 1) + j]! : 0;
			}
			let value = matrix[others[i]! * k + target]!;
			for (let j = 0; j < i; j++) {
				if (++operations === 2048) {
					operations = 0;
					await checkpoint();
				}
				value -= L[i * (k - 1) + j]! * y[j]!;
			}
			y[i] = L[i * (k - 1) + i]! > 0 ? value / L[i * (k - 1) + i]! : 0;
			explained += y[i]! ** 2;
		}
		const residual = 1 - explained;
		result[target] = residual <= 1e-10 ? Infinity : 1 / residual;
	}
	return result;
}

/** @internal */
export async function diagnosticPartitionRows(
	n: number,
	partition: StratifiedPartitionRequest | undefined,
	stratified: boolean | null,
	balance: DatasetClassBalance | null,
	checkpoint: Checkpoint
): Promise<{ rows: number | null; issue: StratifiedPartitionIssue | null }> {
	if (!partition) return { rows: n, issue: null };
	if (stratified && balance) {
		if (partition.kind !== 'holdout' && balance.labels.length < 2)
			return { rows: null, issue: null };
		const feasibility = checkStratifiedPartition(balance.counts, partition);
		if (!feasibility.feasible) return { rows: null, issue: feasibility.issue };
		if (partition.kind === 'holdout')
			return { rows: n - Math.round(partition.testRatio * n), issue: null };
		const outer = partition.kind === 'k-fold' ? partition.folds : partition.outerFolds;
		let smallest = n;
		let operations = 0;
		await checkpoint();
		for (let f = 0; f < outer; f++) {
			const remaining: number[] = [];
			let m = 0;
			for (const count of balance.counts) {
				if (++operations === 2048) {
					operations = 0;
					await checkpoint();
				}
				const value =
					count -
					(Math.floor(((f + 1) * count) / outer) - Math.floor((f * count) / outer));
				remaining.push(value);
				m += value;
			}
			if (partition.kind === 'k-fold') smallest = Math.min(smallest, m);
			else
				for (let g = 0; g < partition.innerFolds; g++) {
					let held = 0;
					for (const count of remaining) {
						if (++operations === 2048) {
							operations = 0;
							await checkpoint();
						}
						held =
							held +
							Math.floor(((g + 1) * count) / partition.innerFolds) -
							Math.floor((g * count) / partition.innerFolds);
					}
					smallest = Math.min(smallest, m - held);
				}
		}
		return { rows: smallest, issue: null };
	}
	if (partition.kind === 'holdout') return { rows: null, issue: null };
	const count = partition.kind === 'k-fold' ? partition.folds : partition.outerFolds;
	const code = foldCountIssue(count, n);
	const parameter = partition.kind === 'k-fold' ? 'folds' : 'outerFolds';
	if (code)
		return {
			rows: null,
			issue: {
				code,
				parameter,
				message: `${parameter} (${String(count)}) is not feasible for ${n} rows.`
			}
		};
	const m = n - Math.ceil(n / count);
	if (partition.kind === 'k-fold') return { rows: m, issue: null };
	const inner = foldCountIssue(partition.innerFolds, m);
	if (inner)
		return {
			rows: null,
			issue: {
				code: inner,
				parameter: 'innerFolds',
				message: `innerFolds (${String(partition.innerFolds)}) is not feasible for ${m} rows.`
			}
		};
	return { rows: m - Math.ceil(m / partition.innerFolds), issue: null };
}

/** Compute diagnostics over loaded row-major values and an optional fitted transformer. @internal */
export async function computeDiagnosticsKernel(
	features: Float64Array,
	targets: Float64Array | undefined,
	resolved: ResolvedDatasetDiagnosticsRequest,
	preprocessor: FittedTabularPreprocessor | undefined,
	checkpoint: Checkpoint
): Promise<DatasetDiagnostics> {
	const { request, thresholds, limits } = resolved;
	const n = request.data.sampleCount,
		width = request.data.featureCount;
	const source = request.preprocessing?.columns;
	const state = preprocessor?.toJSON().columns;
	const outputColumns = preprocessor ? [...preprocessor.outputColumns] : null;
	const names = preprocessor ? [...preprocessor.featureNamesOut] : null;
	const encodedWidth = names?.length ?? width;
	const columns: DatasetColumnSummary[] = [];
	const numeric = new Map<number, Float64Array>();
	const excluded: DatasetExcludedColumn[] = [];
	const constants = new Map<number, number>();
	const valueSD = new Map<number, number>();
	const grouped = new Map<DatasetFindingCode, DatasetFinding[]>();
	const add = (
		code: DatasetFindingCode,
		severity: 'info' | 'warning',
		cols: number[],
		value: number,
		threshold: number | null,
		classIndex?: number
	) => {
		const finding: DatasetFinding = {
			code,
			severity,
			columns: cols,
			value,
			threshold,
			...(classIndex === undefined ? {} : { classIndex })
		};
		const current = grouped.get(code) ?? [];
		current.push(finding);
		grouped.set(code, current);
	};
	let totalMissing = 0;
	for (let col = 0; col < width; col++) {
		const observed = new Float64Array(n);
		let count = 0;
		await rows(n, checkpoint, (row) => {
			const value = features[row * width + col]!;
			if (!Number.isNaN(value)) observed[count++] = value;
		});
		const missing = n - count,
			missingRate = missing / n;
		totalMissing += missing;
		if (missingRate >= thresholds.highMissingRate)
			add('high-missing-rate', 'warning', [col], missingRate, thresholds.highMissingRate);
		else if (missing > 0) add('missing-values', 'info', [col], missingRate, null);
		const raw = observed.subarray(0, count),
			descriptor = source?.[col],
			fitted = state?.[col];
		if (descriptor?.kind === 'datetime' && fitted?.kind === 'datetime') {
			let min = Infinity,
				max = -Infinity;
			await rows(raw.length, checkpoint, (i) => {
				min = Math.min(min, raw[i]!);
				max = Math.max(max, raw[i]!);
			});
			columns.push({
				index: col,
				name: descriptor.name,
				kind: 'datetime',
				missingCount: missing,
				missingRate,
				observedCount: count,
				min: count ? min : null,
				max: count ? max : null,
				timeZone: fitted.timeZone,
				encodedWidth: outputColumns!.filter((x) => x.sourceIndex === col).length
			});
			continue;
		}
		if (descriptor?.kind === 'categorical' && fitted?.kind === 'categorical') {
			const counts = new Uint32Array(descriptor.categories.length);
			await rows(raw.length, checkpoint, (i) => {
				const code = raw[i]!;
				counts[code] = counts[code]! + 1;
			});
			const levels = descriptor.categories.flatMap((label, index) =>
				counts[index] ? [{ label, count: counts[index]! }] : []
			);
			const rareThreshold =
				thresholds.rareLevelMinFrequency < 1
					? thresholds.rareLevelMinFrequency * n
					: thresholds.rareLevelMinFrequency;
			const rareLevelCount = levels.filter((level) => level.count < rareThreshold).length;
			const encoding = fitted.encoding;
			const infrequentLevelCount =
				encoding.kind === 'one-hot' ? encoding.infrequent.length : 0;
			const mapped = outputColumns!.filter((x) => x.sourceIndex === col);
			columns.push({
				index: col,
				name: descriptor.name,
				kind: 'categorical',
				missingCount: missing,
				missingRate,
				observedCount: count,
				levelCount: levels.length,
				levels,
				rareLevelCount,
				encoding: encoding.kind,
				infrequentLevelCount,
				encodedWidth: mapped.length
			});
			const hotWidth = mapped.filter(
				(x) => x.role === 'category' || x.role === 'infrequent'
			).length;
			if (encoding.kind === 'one-hot' && hotWidth >= thresholds.oneHotWidth)
				add('large-one-hot-expansion', 'info', [col], hotWidth, thresholds.oneHotWidth);
			if (rareLevelCount) add('rare-levels', 'info', [col], rareLevelCount, rareThreshold);
			if (encoding.kind === 'ordinal') {
				const values = new Float64Array(n);
				await rows(n, checkpoint, (row) => {
					const code = features[row * width + col]!;
					const label = Number.isNaN(code)
						? fitted.imputation.value
						: descriptor.categories[code];
					values[row] = encoding.order.findIndex((x) => x === label);
				});
				valueSD.set(col, (await moments(values, checkpoint)).sd / encoding.scale);
			}
			continue;
		}
		const sorted = raw.slice();
		await sortObserved(sorted, checkpoint);
		const stats = count ? await moments(raw, checkpoint) : null;
		const q1 = count ? quantile(sorted, 0.25) : null,
			median = count ? quantile(sorted, 0.5) : null,
			q3 = count ? quantile(sorted, 0.75) : null;
		const iqr = q1 !== null && q3 !== null ? q3 - q1 : null;
		if (iqr !== null && !Number.isFinite(iqr))
			throw new TrainingError('numerical-failure', 'Dataset statistics are not finite.');
		columns.push({
			index: col,
			name: descriptor?.name ?? null,
			kind: 'numeric',
			missingCount: missing,
			missingRate,
			observedCount: count,
			mean: stats?.mean ?? null,
			standardDeviation: stats?.sd ?? null,
			min: count ? sorted[0]! : null,
			q1,
			median,
			q3,
			max: count ? sorted[count - 1]! : null,
			iqr
		});
		if (!count) {
			excluded.push({ index: col, reason: 'no-observed-values' });
			continue;
		}
		const values = new Float64Array(n);
		await rows(n, checkpoint, (row) => {
			const value = features[row * width + col]!;
			values[row] =
				Number.isNaN(value) && fitted?.kind === 'numeric' ? fitted.imputation.value : value;
		});
		const fittedStats = fitted?.kind === 'numeric' ? await moments(values, checkpoint) : stats!;
		valueSD.set(col, fittedStats.sd / (fitted?.kind === 'numeric' ? fitted.scale : 1));
		if (fittedStats.scaledSD === 0) {
			excluded.push({ index: col, reason: 'constant' });
			constants.set(col, fittedStats.mean);
		} else numeric.set(col, values);
	}
	if (!preprocessor && totalMissing)
		add(
			'missing-without-imputation',
			'warning',
			columns.filter((c) => c.missingCount > 0).map((c) => c.index),
			totalMissing,
			null
		);
	let eligible = [...numeric.keys()];
	const rowIndices: number[] = [];
	await rows(n, checkpoint, (row) => {
		if (preprocessor || eligible.every((i) => !Number.isNaN(numeric.get(i)![row]!)))
			rowIndices.push(row);
	});
	const used = rowIndices.length;
	if (!preprocessor && used >= 2) {
		const remaining: number[] = [];
		for (const i of eligible) {
			const v = await selectRows(numeric.get(i)!, rowIndices, checkpoint);
			const m = await moments(v, checkpoint);
			if (m.scaledSD !== 0) remaining.push(i);
			else {
				excluded.push({ index: i, reason: 'constant' });
				constants.set(i, m.mean);
			}
		}
		eligible = remaining;
	}
	excluded.sort((a, b) => a.index - b.index);
	for (const [i, value] of [...constants].sort((a, b) => a[0] - b[0]))
		add('constant-column', 'info', [i], value, null);
	const positive = [...valueSD].filter(([, sd]) => sd > 0).sort((a, b) => a[0] - b[0]);
	let scale: DatasetDiagnostics['scale'] = null;
	if (positive.length >= 2) {
		let min = positive[0]!,
			max = positive[0]!;
		for (const item of positive) {
			if (item[1] < min[1]) min = item;
			if (item[1] > max[1]) max = item;
		}
		scale = { ratio: max[1] / min[1], largestColumn: max[0], smallestColumn: min[0] };
		if (!Number.isFinite(scale.ratio))
			throw new TrainingError('numerical-failure', 'Dataset scale ratio is not finite.');
	}
	const sensitivity = request.model ? resolveInputScaleSensitivity(request.model) : null;
	if (
		scale &&
		scale.ratio >= thresholds.scaleRatio &&
		(sensitivity === null || sensitivity === 'sensitive')
	)
		add(
			'scale-disparity',
			sensitivity === null ? 'info' : 'warning',
			[scale.largestColumn, scale.smallestColumn],
			scale.ratio,
			thresholds.scaleRatio
		);
	let correlation: DatasetDiagnostics['correlation'] = null,
		varianceInflation: DatasetDiagnostics['varianceInflation'] = null;
	const k = eligible.length;
	if (used >= 2 && k >= 2) {
		if (k > limits.maxCorrelationColumns)
			add('correlation-skipped', 'info', [], k, limits.maxCorrelationColumns);
		else {
			const matrix = new Float64Array(k * k),
				vals: Float64Array[] = [],
				means: Awaited<ReturnType<typeof moments>>[] = [];
			for (const i of eligible) {
				const values = numeric.get(i)!;
				vals.push(values);
				const selected = await selectRows(values, rowIndices, checkpoint);
				means.push(await moments(selected, checkpoint));
			}
			for (let i = 0; i < k; i++)
				for (let j = i; j < k; j++) {
					let cross = 0;
					await rows(used, checkpoint, (row) => {
						const sourceRow = rowIndices[row]!;
						cross +=
							centredValue(vals[i]![sourceRow]!, means[i]!) *
							centredValue(vals[j]![sourceRow]!, means[j]!);
					});
					const r =
						i === j
							? 1
							: Math.max(
									-1,
									Math.min(
										1,
										cross / (used * means[i]!.scaledSD * means[j]!.scaledSD)
									)
								);
					if (!Number.isFinite(r))
						throw new TrainingError(
							'numerical-failure',
							'Dataset correlation is not finite.'
						);
					matrix[i * k + j] = matrix[j * k + i] = r;
					if (i !== j && Math.abs(r) >= thresholds.correlation)
						add(
							'high-correlation',
							'info',
							[eligible[i]!, eligible[j]!],
							r,
							thresholds.correlation
						);
				}
			correlation = {
				columns: [...eligible],
				matrix: { data: matrix, shape: [k, k] },
				rowsUsed: used
			};
			if (k > limits.maxVifColumns) add('vif-skipped', 'info', [], k, limits.maxVifColumns);
			else if (used <= k) add('vif-insufficient-rows', 'info', [], used, k);
			else {
				const values = await diagnosticVifs(matrix, k, checkpoint);
				varianceInflation = { columns: [...eligible], values };
				for (let i = 0; i < k; i++)
					if (values[i] === Infinity)
						add('perfect-collinearity', 'warning', [eligible[i]!], Infinity, null);
					else if (values[i]! >= thresholds.vif)
						add('high-vif', 'warning', [eligible[i]!], values[i]!, thresholds.vif);
			}
		}
	}
	let balance: DatasetClassBalance | null = null;
	if (resolved.usesTargets && targets) {
		let max = 0;
		await rows(n, checkpoint, (i) => {
			max = Math.max(max, targets[i]!);
		});
		const labels = request.classLabels
			? [...request.classLabels]
			: Array.from({ length: max + 1 }, (_, i) => i);
		const counts = Array.from({ length: labels.length }, () => 0);
		await rows(n, checkpoint, (i) => {
			counts[targets[i]!]!++;
		});
		let minority = 0,
			majority = 0;
		for (let i = 1; i < counts.length; i++) {
			if (counts[i]! < counts[minority]!) minority = i;
			if (counts[i]! > counts[majority]!) majority = i;
		}
		const imbalanceRatio =
			counts[minority] === 0 ? Infinity : counts[majority]! / counts[minority]!;
		balance = {
			labels,
			counts,
			minorityClassIndex: minority,
			majorityClassIndex: majority,
			imbalanceRatio
		};
		const observed = counts.filter((x) => x > 0).length;
		if (observed < 2) add('single-observed-class', 'warning', [], observed, 2);
		for (let i = 0; i < counts.length; i++)
			if (counts[i] === 0) add('empty-class', 'warning', [], 0, null, i);
		if (counts[minority] !== 0 && imbalanceRatio >= thresholds.imbalanceRatio)
			add('class-imbalance', 'info', [], imbalanceRatio, thresholds.imbalanceRatio, minority);
	}
	const partition = await diagnosticPartitionRows(
		n,
		request.partition,
		resolved.stratified,
		balance,
		checkpoint
	);
	const minRows = partition.rows;
	const minority = balance ? balance.counts[balance.minorityClassIndex]! : null;
	const epv = minority === null ? null : minority / encodedWidth;
	if (minRows !== null && encodedWidth >= minRows)
		add('features-exceed-rows', 'warning', [], encodedWidth, minRows);
	else if (minRows !== null && encodedWidth / minRows >= thresholds.dimensionalityRatio)
		add(
			'features-approach-rows',
			'info',
			[],
			encodedWidth / minRows,
			thresholds.dimensionalityRatio
		);
	if (epv !== null && epv < thresholds.minEventsPerVariable)
		add('low-events-per-variable', 'warning', [], epv, thresholds.minEventsPerVariable);
	const order: DatasetFindingCode[] = [
		'missing-without-imputation',
		'high-missing-rate',
		'missing-values',
		'constant-column',
		'scale-disparity',
		'perfect-collinearity',
		'high-vif',
		'high-correlation',
		'correlation-skipped',
		'vif-skipped',
		'vif-insufficient-rows',
		'features-exceed-rows',
		'features-approach-rows',
		'low-events-per-variable',
		'single-observed-class',
		'empty-class',
		'class-imbalance',
		'large-one-hot-expansion',
		'rare-levels'
	];
	return {
		columns,
		excludedFromCorrelation: excluded,
		correlation,
		varianceInflation,
		scale,
		inputScaleSensitivity: sensitivity,
		dimensionality: {
			rowCount: n,
			sourceColumnCount: width,
			encodedColumnCount: encodedWidth,
			featureNamesOut: names,
			outputColumns,
			minTrainingRows: minRows,
			partitionStratified: resolved.stratified,
			partitionIssue: partition.issue,
			minorityClassCount: minority,
			eventsPerVariable: epv
		},
		classBalance: balance,
		thresholds: resolved.thresholds,
		limits: resolved.limits,
		findings: order.flatMap((code) => grouped.get(code) ?? [])
	};
}
