import type { ClassificationLabel } from '../types';
import type {
	BinaryClassificationMetrics,
	MulticlassClassificationMetrics,
	MetricValue,
	ProbabilitySource,
	RankingScoreSource
} from '../metrics/types';
import {
	classificationDiagnosticsFromIndices,
	MAX_DIAGNOSTIC_CLASSES
} from '../metrics/diagnostics';
import { evaluateClassification } from '../metrics/classification-report';
import { compareClassificationLabels } from '../metrics/labels';
import { TrainingError, createAbortError } from './errors';
import { createRandom } from './partitions';

export type ClassificationBaseline = 'most-frequent' | 'stratified';
export interface PartitionedClassifierEvaluationOptions {
	readonly outputs?: boolean;
	readonly reports?: boolean;
	readonly trainingReports?: boolean;
	readonly baselines?: readonly ClassificationBaseline[];
	readonly positiveLabel?: ClassificationLabel;
}
export interface ClassificationPartitionCounts {
	readonly balancedAccuracy: number;
	readonly macroF1: number;
	readonly predictedCount: Uint32Array;
	readonly precisionPerClass: Float32Array;
	readonly recallPerClass: Float32Array;
	readonly f1PerClass: Float32Array;
	readonly matthewsCorrelation: MetricValue<number>;
}
export type ClassificationPartitionReport = ClassificationPartitionCounts &
	(
		| Omit<BinaryClassificationMetrics, 'matthewsCorrelation'>
		| Omit<MulticlassClassificationMetrics, 'matthewsCorrelation'>
	);
export interface ClassificationPartitionReports {
	readonly partitions: readonly ClassificationPartitionReport[];
	readonly pooled: ClassificationPartitionReport;
}
export interface ClassificationBaselineEvaluation extends ClassificationPartitionReports {
	readonly strategy: ClassificationBaseline;
}
export interface ClassifierEvaluationOutputs {
	readonly sourceRowIndex: Uint32Array;
	readonly partitionIndex: Uint32Array;
	readonly trueIndex: Uint32Array;
	readonly predictedIndex: Uint32Array;
	readonly probabilities: Float64Array | null;
	readonly probabilitySource: ProbabilitySource | null;
	readonly positiveScores: Float64Array | null;
	readonly rankingScoreSource: RankingScoreSource | null;
}
export interface ClassifierEvaluationResult {
	readonly classLabels: readonly ClassificationLabel[];
	readonly positiveLabel: ClassificationLabel | null;
	readonly outputs?: ClassifierEvaluationOutputs;
	readonly reports?: ClassificationPartitionReports;
	readonly trainingReports?: readonly ClassificationPartitionReport[];
	readonly baselines?: readonly ClassificationBaselineEvaluation[];
}

/** Internal data for one partition, aligned to the effective class axis. */
export interface ClassificationEvaluationBlock {
	readonly sourceRowIndex: Uint32Array;
	readonly partitionIndex: number;
	readonly trueIndex: Uint32Array;
	readonly predictedIndex: Uint32Array;
	readonly probabilities?: Float64Array;
	readonly probabilityRow?: Float64Array;
	readonly probabilitySource?: ProbabilitySource;
	readonly positiveScores?: Float64Array;
	readonly rankingScoreSource?: RankingScoreSource;
	readonly unseenLabels: readonly ClassificationLabel[];
}
function invalid(message: string): never {
	throw new TrainingError('invalid-request', message);
}
function check(signal?: AbortSignal): void {
	if (signal?.aborted) throw createAbortError();
}
/** Validate optional evaluation flags and resolve its positive label. @internal */
export function validateClassifierEvaluation(
	options: PartitionedClassifierEvaluationOptions,
	labels: readonly ClassificationLabel[]
): ClassificationLabel | null {
	if (
		!options ||
		typeof options !== 'object' ||
		Array.isArray(options) ||
		Object.keys(options).some(
			(k) =>
				!['outputs', 'reports', 'trainingReports', 'baselines', 'positiveLabel'].includes(k)
		)
	)
		invalid('Invalid evaluation options.');
	for (const key of ['outputs', 'reports', 'trainingReports'] as const)
		if (options[key] !== undefined && typeof options[key] !== 'boolean')
			invalid('Invalid evaluation flag.');
	if (
		options.baselines !== undefined &&
		(!Array.isArray(options.baselines) ||
			options.baselines.length > 2 ||
			(options.baselines.length > 0 &&
				options.baselines[0] !== 'most-frequent' &&
				options.baselines[0] !== 'stratified') ||
			(options.baselines.length > 1 &&
				((options.baselines[1] !== 'most-frequent' &&
					options.baselines[1] !== 'stratified') ||
					options.baselines[0] === options.baselines[1])))
	)
		invalid('Invalid evaluation baselines.');
	if (!labels.length || labels.length > MAX_DIAGNOSTIC_CLASSES) invalid('Invalid class axis.');
	if (
		options.positiveLabel !== undefined &&
		(labels.length !== 2 || !labels.includes(options.positiveLabel))
	)
		invalid('Invalid evaluation positive label.');
	return labels.length === 2 ? (options.positiveLabel ?? labels[1]!) : null;
}
export function checkEvaluationFloatExtent(length: number): void {
	if (!Number.isSafeInteger(length) || length < 0 || !Number.isSafeInteger(length * 8))
		throw new TrainingError('wasm-out-of-memory', 'Evaluation output is too large.');
}
export function allocateEvaluationFloat(length: number): Float64Array {
	checkEvaluationFloatExtent(length);
	try {
		return new Float64Array(length);
	} catch {
		throw new TrainingError('wasm-out-of-memory', 'Unable to allocate evaluation output.');
	}
}
export function allocateEvaluationUint(length: number): Uint32Array {
	if (
		!Number.isSafeInteger(length) ||
		length < 0 ||
		length > 0xffffffff ||
		!Number.isSafeInteger(length * 4)
	)
		throw new TrainingError('wasm-out-of-memory', 'Evaluation output is too large.');
	try {
		return new Uint32Array(length);
	} catch {
		throw new TrainingError('wasm-out-of-memory', 'Unable to allocate evaluation output.');
	}
}
/** Convert allocation failures at an evaluation-owned allocation boundary. @internal */
export function evaluationAllocation<T>(allocate: () => T): T {
	try {
		return allocate();
	} catch (error) {
		if (error instanceof RangeError)
			throw new TrainingError('wasm-out-of-memory', 'Unable to allocate evaluation output.');
		throw error;
	}
}
/** Align a fit's outputs to the request class axis. @internal */
export function makeEvaluationBlock(args: {
	readonly sourceRowIndex: Uint32Array;
	readonly partitionIndex: number;
	readonly truth: readonly ClassificationLabel[];
	readonly predictions: readonly ClassificationLabel[];
	readonly fittedLabels: readonly ClassificationLabel[];
	readonly classLabels: readonly ClassificationLabel[];
	readonly positiveLabel: ClassificationLabel | null;
	readonly probabilities?: Float64Array;
	readonly probabilitySource?: ProbabilitySource;
	readonly decisionScores?: Float64Array;
	readonly decisionPositiveLabel?: ClassificationLabel;
	readonly signal?: AbortSignal;
}): ClassificationEvaluationBlock {
	return evaluationAllocation(() => {
		check(args.signal);
		const {
			sourceRowIndex: rows,
			truth,
			predictions,
			fittedLabels,
			classLabels: labels,
			positiveLabel
		} = args;
		const n = rows.length,
			k = labels.length;
		if (
			!n ||
			truth.length !== n ||
			predictions.length !== n ||
			(args.probabilities && args.probabilities.length !== n * fittedLabels.length) ||
			(args.decisionScores && args.decisionScores.length !== n)
		)
			throw new TrainingError(
				'numerical-failure',
				'Invalid classifier evaluation output shape.'
			);
		const lookup = new Map(labels.map((x, i) => [x, i])),
			trueIndex = allocateEvaluationUint(n),
			predictedIndex = allocateEvaluationUint(n);
		const unseen = new Set<ClassificationLabel>();
		for (let i = 0; i < n; i++) {
			if (i % 4096 === 0) check(args.signal);
			const t = lookup.get(truth[i]!),
				p = lookup.get(predictions[i]!);
			if (t === undefined || p === undefined)
				throw new TrainingError(
					'numerical-failure',
					'Predicted or true label is outside the class axis.'
				);
			trueIndex[i] = t;
			predictedIndex[i] = p;
			if (!fittedLabels.includes(truth[i]!)) unseen.add(truth[i]!);
		}
		let probabilities: Float64Array | undefined;
		if (args.probabilities) {
			if (!args.probabilitySource)
				throw new TrainingError('numerical-failure', 'Missing probability source.');
			probabilities = allocateEvaluationFloat(n * k);
			for (let c = 0; c < fittedLabels.length; c++) {
				const dest = lookup.get(fittedLabels[c]!);
				if (dest === undefined)
					throw new TrainingError(
						'numerical-failure',
						'Fitted class is outside the class axis.'
					);
				for (let r = 0; r < n; r++)
					probabilities[r * k + dest] = args.probabilities[r * fittedLabels.length + c]!;
			}
		}
		let positiveScores: Float64Array | undefined,
			rankingScoreSource: RankingScoreSource | undefined;
		if (k === 2 && positiveLabel !== null) {
			if (args.decisionScores) {
				positiveScores = allocateEvaluationFloat(n);
				const sign = args.decisionPositiveLabel === positiveLabel ? 1 : -1;
				for (let i = 0; i < n; i++) positiveScores[i] = sign * args.decisionScores[i]!;
				rankingScoreSource = 'decision-function';
			} else if (probabilities) {
				positiveScores = allocateEvaluationFloat(n);
				const c = lookup.get(positiveLabel)!;
				for (let i = 0; i < n; i++) positiveScores[i] = probabilities[i * k + c]!;
				rankingScoreSource = 'probability';
			}
		}
		return {
			sourceRowIndex: evaluationAllocation(() => rows.slice()),
			partitionIndex: args.partitionIndex,
			trueIndex,
			predictedIndex,
			...(probabilities ? { probabilities, probabilitySource: args.probabilitySource } : {}),
			...(positiveScores ? { positiveScores, rankingScoreSource } : {}),
			unseenLabels: [...unseen].sort(compareClassificationLabels)
		};
	});
}
/** Build a report from aligned rows without exposing borrowed buffers. @internal */
export function classificationPartitionReport(
	block: ClassificationEvaluationBlock,
	labels: readonly ClassificationLabel[],
	positive: ClassificationLabel | null
): ClassificationPartitionReport {
	return evaluationAllocation(() => {
		const truth = Array.from(block.trueIndex, (i) => labels[i]!),
			pred = Array.from(block.predictedIndex, (i) => labels[i]!);
		const diagnostics = classificationDiagnosticsFromIndices(
			block.trueIndex,
			block.predictedIndex,
			labels
		);
		const expanded =
			block.probabilities ??
			(block.probabilityRow
				? allocateEvaluationFloat(block.trueIndex.length * labels.length)
				: undefined);
		if (block.probabilityRow && expanded)
			for (let r = 0; r < block.trueIndex.length; r++)
				expanded.set(block.probabilityRow, r * labels.length);
		const report = evaluateClassification({
			task: 'single-label',
			classes: labels,
			yTrue: truth,
			yPred: pred,
			probabilities: expanded,
			probabilitySource: block.probabilitySource,
			...(positive !== null ? { positiveLabel: positive } : {}),
			...(labels.length === 2 && block.positiveScores
				? { binaryDecisionScores: block.positiveScores }
				: {}),
			completeMetrics: true
		});
		if (report.task === 'multi-label') throw new Error('Unexpected multi-label report.');
		const missing = { available: false as const, reason: 'unseen-validation-labels' as const };
		const undefinedRank = {
			available: false as const,
			reason: 'undefined-for-validation-classes' as const
		};
		const { matthewsCorrelation, rankingScoreSource: ignoredRankingSource, ...rest } = report;
		void ignoredRankingSource;
		const adjusted = {
			...rest,
			unseenLabels: [...block.unseenLabels],
			...(block.unseenLabels.length
				? {
						logLoss: missing,
						brierScore: missing,
						rocAuc: missing,
						averagePrecision: missing,
						...(report.task === 'multiclass'
							? { rocAucPerClass: missing, averagePrecisionPerClass: missing }
							: {})
					}
				: {}),
			...(labels.length === 1
				? { rocAuc: undefinedRank, averagePrecision: undefinedRank }
				: {}),
			...(labels.length > 1 && report.rankingScoreSource
				? { rankingScoreSource: report.rankingScoreSource }
				: {}),
			...(labels.length === 2 && block.rankingScoreSource
				? { rankingScoreSource: block.rankingScoreSource }
				: {})
		};
		return {
			...adjusted,
			balancedAccuracy: diagnostics.recall,
			macroF1: diagnostics.f1,
			predictedCount: diagnostics.predictedCount,
			precisionPerClass: diagnostics.precisionPerClass,
			recallPerClass: diagnostics.recallPerClass,
			f1PerClass: diagnostics.f1PerClass,
			matthewsCorrelation: { available: true, value: matthewsCorrelation }
		} as ClassificationPartitionReport;
	});
}
/** Scatter aligned partition blocks into independent source-ordered outputs. @internal */
export function combineEvaluationBlocks(
	blocks: readonly ClassificationEvaluationBlock[],
	width: number,
	signal?: AbortSignal
): ClassificationEvaluationBlock {
	return evaluationAllocation(() => {
		check(signal);
		const n = blocks.reduce((sum, b) => sum + b.trueIndex.length, 0);
		const rows: {
			source: number;
			partition: number;
			block: ClassificationEvaluationBlock;
			offset: number;
		}[] = [];
		for (const b of blocks) {
			check(signal);
			for (let i = 0; i < b.trueIndex.length; i++) {
				if (i % 4096 === 0) check(signal);
				rows.push({
					source: b.sourceRowIndex[i]!,
					partition: b.partitionIndex,
					block: b,
					offset: i
				});
			}
		}
		rows.sort((a, b) => a.source - b.source);
		const sourceRowIndex = allocateEvaluationUint(n),
			trueIndex = allocateEvaluationUint(n),
			predictedIndex = allocateEvaluationUint(n);
		const allProb = blocks.every(
				(b) =>
					!!(b.probabilities || b.probabilityRow) &&
					b.probabilitySource === blocks[0]?.probabilitySource
			),
			allScores = blocks.every(
				(b) => !!b.positiveScores && b.rankingScoreSource === blocks[0]?.rankingScoreSource
			);
		const probabilities = allProb ? allocateEvaluationFloat(n * width) : undefined,
			positiveScores = allScores ? allocateEvaluationFloat(n) : undefined;
		for (let i = 0; i < n; i++) {
			if (i % 4096 === 0) check(signal);
			const { source, block, offset } = rows[i]!;
			sourceRowIndex[i] = source;
			trueIndex[i] = block.trueIndex[offset]!;
			predictedIndex[i] = block.predictedIndex[offset]!;
			if (probabilities)
				probabilities.set(
					block.probabilityRow ??
						block.probabilities!.subarray(offset * width, (offset + 1) * width),
					i * width
				);
			if (positiveScores) positiveScores[i] = block.positiveScores![offset]!;
		}
		const unseenLabels = [...new Set(blocks.flatMap((b) => b.unseenLabels))].sort(
			compareClassificationLabels
		);
		return {
			sourceRowIndex,
			partitionIndex: 0,
			trueIndex,
			predictedIndex,
			...(probabilities
				? { probabilities, probabilitySource: blocks[0]!.probabilitySource }
				: {}),
			...(positiveScores
				? { positiveScores, rankingScoreSource: blocks[0]!.rankingScoreSource }
				: {}),
			unseenLabels
		};
	});
}
/** Produce baseline predictions from training codes and validation rows. @internal */
export function baselineEvaluationBlock(
	strategy: ClassificationBaseline,
	partitionIndex: number,
	trainingCodes: Uint32Array,
	validationCodes: Uint32Array,
	validationIndices: Uint32Array,
	labels: readonly ClassificationLabel[],
	positive: ClassificationLabel | null,
	randomState = 0,
	signal?: AbortSignal
): ClassificationEvaluationBlock {
	return evaluationAllocation(() => {
		const k = labels.length,
			n = validationIndices.length,
			counts = allocateEvaluationUint(k);
		for (let i = 0; i < trainingCodes.length; i++) {
			if (i % 4096 === 0) check(signal);
			const c = trainingCodes[i]!;
			if (c >= k) invalid('Training class outside axis.');
			counts[c]!++;
		}
		if (!trainingCodes.length) invalid('Empty baseline training partition.');
		let winner = 0;
		for (let c = 1; c < k; c++) if (counts[c]! > counts[winner]!) winner = c;
		const random = createRandom((randomState | 0) ^ Math.imul(partitionIndex + 1, 0x9e3779b9));
		const order = Uint32Array.from({ length: n }, (_, i) => i);
		order.sort((a, b) => validationIndices[a]! - validationIndices[b]!);
		const predicted = allocateEvaluationUint(n);
		for (let position = 0; position < order.length; position++) {
			if (position % 4096 === 0) check(signal);
			const i = order[position]!;
			if (strategy === 'most-frequent') {
				predicted[i] = winner;
				continue;
			}
			const draw = random() * trainingCodes.length;
			let cumulative = 0;
			for (let c = 0; c < k; c++) {
				cumulative += counts[c]!;
				if (cumulative > draw) {
					predicted[i] = c;
					break;
				}
			}
		}
		const fitted = labels.map((_, j) => j).filter((j) => counts[j]! > 0);
		const probabilities = allocateEvaluationFloat(n * fitted.length);
		for (let r = 0; r < n; r++) {
			if (r % 4096 === 0) check(signal);
			for (let c = 0; c < fitted.length; c++)
				probabilities[r * fitted.length + c] =
					strategy === 'most-frequent'
						? Number(fitted[c] === winner)
						: counts[fitted[c]!]! / trainingCodes.length;
		}
		const block = makeEvaluationBlock({
			sourceRowIndex: validationIndices,
			partitionIndex,
			truth: Array.from(validationCodes, (c) => labels[c]!),
			predictions: Array.from(predicted, (c) => labels[c]!),
			fittedLabels: fitted.map((i) => labels[i]!),
			classLabels: labels,
			positiveLabel: positive,
			probabilities,
			probabilitySource: 'native',
			signal
		});
		const { probabilities: expanded, ...compact } = block;
		const probabilityRow = evaluationAllocation(() => expanded!.slice(0, k));
		return { ...compact, probabilityRow };
	});
}

/** Assemble requested properties from completed partition blocks. @internal */
export function buildClassifierEvaluationResult(
	options: PartitionedClassifierEvaluationOptions,
	labels: readonly ClassificationLabel[],
	blocks: readonly ClassificationEvaluationBlock[],
	trainingReports: readonly ClassificationPartitionReport[],
	baselines: readonly {
		readonly strategy: ClassificationBaseline;
		readonly blocks: readonly ClassificationEvaluationBlock[];
	}[],
	signal?: AbortSignal
): ClassifierEvaluationResult {
	return evaluationAllocation(() => {
		const positiveLabel = validateClassifierEvaluation(options, labels);
		check(signal);
		const result: {
			classLabels: readonly ClassificationLabel[];
			positiveLabel: ClassificationLabel | null;
			outputs?: ClassifierEvaluationOutputs;
			reports?: ClassificationPartitionReports;
			trainingReports?: readonly ClassificationPartitionReport[];
			baselines?: readonly ClassificationBaselineEvaluation[];
		} = { classLabels: [...labels], positiveLabel };
		if (options.outputs || options.reports) {
			const ordered = [...blocks].sort((a, b) => a.partitionIndex - b.partitionIndex);
			const pooled = combineEvaluationBlocks(ordered, labels.length, signal);
			if (options.reports) {
				const partitions = ordered.map((b) => {
					check(signal);
					return classificationPartitionReport(b, labels, positiveLabel);
				});
				check(signal);
				result.reports = {
					partitions,
					pooled: classificationPartitionReport(pooled, labels, positiveLabel)
				};
			}
			if (options.outputs) {
				const partitionBySource = new Map<number, number>();
				for (const block of ordered)
					for (const row of block.sourceRowIndex)
						partitionBySource.set(row, block.partitionIndex);
				const partitionIndex = evaluationAllocation(() =>
					Uint32Array.from(pooled.sourceRowIndex, (row) => partitionBySource.get(row)!)
				);
				result.outputs = {
					sourceRowIndex: pooled.sourceRowIndex,
					partitionIndex,
					trueIndex: pooled.trueIndex,
					predictedIndex: pooled.predictedIndex,
					probabilities: pooled.probabilities ?? null,
					probabilitySource: pooled.probabilitySource ?? null,
					positiveScores: pooled.positiveScores ?? null,
					rankingScoreSource: pooled.rankingScoreSource ?? null
				};
			}
		}
		if (options.trainingReports) result.trainingReports = [...trainingReports];
		if (options.baselines?.length) {
			result.baselines = baselines.map(({ strategy, blocks }) => {
				check(signal);
				const ordered = [...blocks].sort((a, b) => a.partitionIndex - b.partitionIndex);
				const partitions = ordered.map((b) => {
					check(signal);
					return classificationPartitionReport(b, labels, positiveLabel);
				});
				check(signal);
				const pooled = classificationPartitionReport(
					combineEvaluationBlocks(ordered, labels.length, signal),
					labels,
					positiveLabel
				);
				return { strategy, partitions, pooled };
			});
		}
		check(signal);
		return result;
	});
}
