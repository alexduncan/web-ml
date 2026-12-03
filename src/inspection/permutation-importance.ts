import { extractLabels, to2DArray } from '../core/array-inputs';
import { accuracyScore, f1Score, meanSquaredError, r2Score } from '../metrics';
import { canonicalScoring, SCORER_DEFINITIONS, selectSingleLabelScore } from '../metrics/scorers';
import { evaluateRegressionInternal } from '../metrics/regression-report';
import { alignProbabilityColumns } from '../training/model-evaluation';
import { SVC } from '../models/support-vector-machines/support-vector-classifier';
import type { ClassificationScoring, RegressionScoring } from '../training/cross-validation';
import { createAbortError } from '../training/errors';
import { createRandom, shuffle } from '../training/partitions';
import type {
	ClassificationLabel,
	Classifier,
	MatrixLike,
	NumericTensor,
	Regressor,
	VectorLike
} from '../types';

/**
 * Classifiers use exactly the tuning catalogue's ClassificationScoring and regressors use RegressionScoring.
 */
export type PermutationImportanceScoring = ClassificationScoring | RegressionScoring;

/** Evaluation rows for {@link permutationImportance}, in the model's input space. */
export interface PermutationImportanceData {
	/** Feature matrix with shape `[nSamples, nFeatures]`. */
	readonly features: MatrixLike;
	/** Class labels for classifiers or numeric targets for regressors, one per row. */
	readonly targets: readonly ClassificationLabel[] | VectorLike;
}

/** Options for {@link permutationImportance}. */
export interface PermutationImportanceOptions {
	/** Scorer applied to unpermuted and permuted predictions. */
	readonly scoring: PermutationImportanceScoring;
	/** Shuffles per permutation unit, an integer of at least 1. Default: `5`. */
	readonly nRepeats?: number;
	/** Finite seed for the permutation streams. Default: `0`. */
	readonly randomState?: number;
	/** Class axis; entry 1 is positive for binary scorers. Default: the model's `classes_`. */
	readonly classLabels?: readonly ClassificationLabel[];
	/**
	 * Columns permuted together, one permutation unit per group, in result order. Each group is a
	 * non-empty array of model-input column indices in `[0, featureCount)`; no column may appear in
	 * more than one group or twice in one group. Columns in no group are never permuted.
	 * Default: each column is its own unit, in column order.
	 */
	readonly featureGroups?: readonly (readonly number[])[];
	/**
	 * One unsigned 32-bit integer key per unit (per group, or per column without `featureGroups`)
	 * seeding that unit's permutation stream instead of its position. Default: the unit's position.
	 * Equal keys share a stream, as does one pair of distinct keys per `randomState` (keys 0 and
	 * 4294967295 when `randomState` is 0); see the specification.
	 */
	readonly groupKeys?: readonly number[];
	/** Aborts the run with an `AbortError`. */
	readonly signal?: AbortSignal;
}

/** Result of {@link permutationImportance}. */
export interface PermutationImportanceResult {
	/** Scorer that was used. */
	readonly scoring: PermutationImportanceScoring;
	/** Score on the unpermuted features. */
	readonly baselineScore: number;
	/** Number of input columns. */
	readonly featureCount: number;
	/** Number of permutation units. */
	readonly groupCount: number;
	/** Shuffles per permutation unit. */
	readonly nRepeats: number;
	/** Mean importance per permutation unit. */
	readonly importancesMean: Float64Array;
	/** Population standard deviation of the importances per permutation unit. */
	readonly importancesStd: Float64Array;
	/** Every importance, `groupCount x nRepeats`, indexed `[g * nRepeats + r]`. */
	readonly importances: Float64Array;
}

/**
 * Measure how much a score falls when each input column or group is shuffled.
 *
 * For each unit and repeat the unit's values are permuted together among the rows with a
 * seeded Fisher-Yates shuffle, the model predicts, and the importance is the score degradation
 * in the scorer's improving direction: `baseline - permuted` for higher-is-better scores,
 * and `permuted - baseline` for lower-is-better scores. Each unit has its own xorshift32
 * stream seeded from `randomState` and its key or position. If a shuffle leaves the outputs used by the scorer unchanged,
 * its importance is exactly 0.
 *
 * The run uses synchronous `predict` on the calling thread, never starts a training worker,
 * yields to the event loop after every evaluation and costs `1 + groupCount * nRepeats`
 * predictions plus one copy of the features. Inputs are never mutated.
 *
 * `'f1'` is binary F1 with entry 1 of the class axis (`classLabels`, otherwise `model.classes_`)
 * as the positive label. Regressors must predict one value per row (shape `[n]` or `[n, 1]`).
 *
 * @param model - A fitted classifier or regressor.
 * @param data - Evaluation features and targets.
 * @param options - Scorer, repeats, seed, class axis, groups, keys and abort signal.
 * @returns Baseline score and the per-unit importances.
 * @throws {RangeError} For invalid options, no rows, non-finite features or targets, mismatched
 * lengths, a scorer that does not suit the model, an invalid class axis, unavailable
 * probabilities or scores, negative targets for logarithmic scores, or predictions that are
 * not one value per row (multi-output regressors), invalid `featureGroups` (not a non-empty
 * array of non-empty, pairwise disjoint arrays of integer column indices in range) or
 * `groupKeys` (not one unsigned 32-bit integer per permutation unit).
 * @throws {DOMException} With name `AbortError` when `signal` aborts.
 * @example
 * ```ts
 * import { permutationImportance } from 'web-ml';
 *
 * const result = await permutationImportance(
 *   model,
 *   { features: [[0, 5], [1, 5], [2, 5], [3, 5]], targets: ['a', 'a', 'b', 'b'] },
 *   { scoring: 'accuracy', nRepeats: 10, randomState: 1 }
 * );
 * console.log(result.importancesMean);
 * ```
 * @example
 * ```ts
 * import { permutationImportance } from 'web-ml';
 * const result = await permutationImportance(model, { features: [[0, 1, 2], [1, 0, 3]], targets: ['a', 'b'] },
 *   { scoring: 'accuracy', featureGroups: [[0, 1], [2]], groupKeys: [42, 7] });
 * console.log(result.groupCount);
 * ```
 */
export async function permutationImportance(
	model: Classifier | Regressor,
	data: PermutationImportanceData,
	options: PermutationImportanceOptions
): Promise<PermutationImportanceResult> {
	const { scoring, signal } = options;
	if (
		!Object.hasOwn(SCORER_DEFINITIONS, scoring) ||
		!['classification', 'binary', 'regression'].includes(SCORER_DEFINITIONS[scoring]?.task)
	)
		throw new RangeError('scoring must belong to ClassificationScoring or RegressionScoring.');
	const canonical = canonicalScoring(scoring);
	const definition = SCORER_DEFINITIONS[canonical];
	const nRepeats = options.nRepeats ?? 5;
	if (!Number.isInteger(nRepeats) || nRepeats < 1)
		throw new RangeError('nRepeats must be an integer of at least 1.');
	const randomState = options.randomState ?? 0;
	if (!Number.isFinite(randomState)) throw new RangeError('randomState must be finite.');

	const classes = (model as { classes_?: readonly ClassificationLabel[] }).classes_;
	const classifier = 'classes_' in model && classes !== undefined;
	const classification = definition.task === 'classification' || definition.task === 'binary';
	if (classification && !classifier)
		throw new RangeError(`Scoring '${scoring}' requires a classifier.`);
	if (!classification && classifier)
		throw new RangeError(`Scoring '${scoring}' requires a regressor, not a classifier.`);

	const matrix = to2DArray(data.features);
	if (matrix.ndim !== 2) throw new RangeError('features must be a 2-D matrix.');
	const rowCount = matrix.shape[0]!;
	const featureCount = matrix.shape[1]!;
	if (rowCount < 1 || featureCount < 1)
		throw new RangeError('features must contain at least one row and one column.');
	const rows: number[][] = [];
	for (let row = 0; row < rowCount; row += 1) {
		const values: number[] = [];
		for (let column = 0; column < featureCount; column += 1) {
			const value = Number(matrix.get([row, column]));
			if (!Number.isFinite(value)) throw new RangeError('features must be finite.');
			values.push(value);
		}
		rows.push(values);
	}
	const targets = extractLabels(data.targets);
	if (targets.length !== rowCount)
		throw new RangeError('targets must have one entry per feature row.');

	let positiveLabel: ClassificationLabel | undefined;
	const axis = options.classLabels ?? classes ?? [];
	const legacyClassification = scoring === 'accuracy' || scoring === 'f1';
	if (scoring === 'f1' || (classification && !legacyClassification)) {
		if (new Set(axis).size !== axis.length)
			throw new RangeError('classLabels must be distinct.');
		if (definition.task === 'binary' && axis.length !== 2)
			throw new RangeError(
				`Scoring '${scoring}' requires a class axis of exactly two labels.`
			);
		positiveLabel = axis[1];
	}
	if (classification && !legacyClassification) {
		if (options.classLabels)
			for (const label of classes!)
				if (!axis.includes(label))
					throw new RangeError(
						`classLabels must contain every fitted class; '${label}' is missing.`
					);
		for (const label of targets)
			if (!axis.includes(label))
				throw new RangeError(`Target label '${label}' is not in the class axis.`);
	}
	const ranking = canonical === 'roc-auc' || canonical === 'average-precision';
	const margins =
		ranking &&
		axis.length === 2 &&
		model instanceof SVC &&
		!model.probability &&
		axis.every((label) => model.classes_.includes(label));
	const needsProbability =
		canonical === 'log-loss' || canonical === 'brier-score' || (ranking && !margins);
	if (
		classification &&
		needsProbability &&
		(typeof (model as Classifier).predictProba !== 'function' ||
			(model instanceof SVC && !model.probability))
	)
		throw new RangeError(
			`Scoring '${scoring}' requires class probabilities, which this model does not provide.`
		);
	let numericTargets: number[] = [];
	if (!classification) {
		numericTargets = targets.map((target) => {
			if (typeof target !== 'number' || !Number.isFinite(target))
				throw new RangeError('Regression targets must be finite numbers.');
			return target;
		});
		if (
			(canonical === 'mean-squared-log-error' ||
				canonical === 'root-mean-squared-log-error') &&
			numericTargets.some((target) => target < 0)
		)
			throw new RangeError(`Scoring '${scoring}' requires non-negative targets.`);
	}

	const groups = options.featureGroups;
	const units: number[][] = [];
	if (groups !== undefined) {
		if (!Array.isArray(groups) || groups.length === 0)
			throw new RangeError('featureGroups must be a non-empty array of column groups.');
		const seen = new Set<number>();
		for (let g = 0; g < groups.length; g += 1) {
			const group = groups[g];
			if (!Array.isArray(group) || group.length === 0)
				throw new RangeError(
					`featureGroups[${g}] must be a non-empty array of column indices.`
				);
			const copy: number[] = [];
			for (let i = 0; i < group.length; i += 1) {
				const column = group[i];
				if (!Number.isInteger(column) || column < 0 || column >= featureCount)
					throw new RangeError(
						`featureGroups[${g}][${i}] must be an integer column index in [0, ${featureCount}).`
					);
				if (seen.has(column))
					throw new RangeError(
						`Column ${column} appears in more than one place in featureGroups.`
					);
				seen.add(column);
				copy.push(column);
			}
			units.push(copy);
		}
	} else {
		for (let column = 0; column < featureCount; column += 1) units.push([column]);
	}
	const groupCount = units.length;
	const suppliedKeys = options.groupKeys;
	const keys: number[] = [];
	if (suppliedKeys !== undefined) {
		if (!Array.isArray(suppliedKeys) || suppliedKeys.length !== groupCount)
			throw new RangeError(
				`groupKeys must have one entry per permutation unit (${groupCount}).`
			);
		for (let g = 0; g < groupCount; g += 1) {
			const key = suppliedKeys[g]!;
			if (!Number.isInteger(key) || key < 0 || key > 4294967295)
				throw new RangeError(`groupKeys[${g}] must be an integer in [0, 4294967295].`);
			keys.push(key);
		}
	} else {
		for (let g = 0; g < groupCount; g += 1) keys.push(g);
	}

	const evaluate = (): number => {
		if (classification) {
			const predicted = (model as Classifier).predict(rows);
			if (predicted.length !== rowCount)
				throw new RangeError('predict must return exactly one label per row.');
			if (legacyClassification)
				return scoring === 'f1'
					? f1Score(targets, predicted, { average: 'binary', positiveLabel })
					: accuracyScore(targets, predicted);
			try {
				let probabilities: Float64Array | undefined;
				if (needsProbability) {
					const p = (model as Classifier).predictProba!(rows);
					try {
						const values = Float64Array.from({ length: p.size }, (_, i) =>
							Number(p.iget(i))
						);
						probabilities = alignProbabilityColumns(values, rowCount, classes!, axis);
					} finally {
						p.dispose();
					}
				}
				const scores = margins
					? (model as SVC).binaryDecisionScores(rows, axis[1]!)
					: undefined;
				return selectSingleLabelScore({
					scoring: canonical,
					classes: axis,
					truth: targets,
					predicted,
					probabilities,
					scores,
					positiveLabel
				});
			} catch (error) {
				throw new RangeError(
					`Scoring '${scoring}' is unavailable: ${error instanceof Error ? error.message : String(error)}.`
				);
			}
		}
		const prediction: NumericTensor = (model as Regressor).predict(rows);
		const shape = Array.from(prediction.shape);
		const singleOutput =
			prediction.size === rowCount &&
			((shape.length === 1 && shape[0] === rowCount) ||
				(shape.length === 2 && shape[0] === rowCount && shape[1] === 1));
		if (!singleOutput)
			throw new RangeError(
				'Permutation importance supports single-output predictions only: predict must return one value per row.'
			);
		const values = Array.from({ length: rowCount }, (_, index) =>
			Number(prediction.iget(index))
		);
		if (scoring === 'r2') return r2Score(numericTargets, values);
		if (scoring === 'mean-squared-error') return meanSquaredError(numericTargets, values);
		try {
			const report = evaluateRegressionInternal(
				{
					yTrue: Float64Array.from(numericTargets),
					yPred: Float64Array.from(values),
					sampleCount: rowCount,
					outputCount: 1
				},
				canonical === 'median-absolute-error'
			);
			const value = report[definition.field as keyof typeof report];
			if (typeof value === 'number') return value;
			if (value && typeof value === 'object' && 'available' in value) {
				if (value.available) return value.value;
				throw new Error(value.reason);
			}
			throw new Error('unavailable');
		} catch (error) {
			throw new RangeError(
				`Scoring '${scoring}' is unavailable: ${error instanceof Error ? error.message : String(error)}.`
			);
		}
	};

	const throwIfAborted = (): void => {
		if (signal?.aborted) throw createAbortError();
	};
	const yieldToEventLoop = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

	throwIfAborted();
	const baselineScore = evaluate();
	await yieldToEventLoop();

	const importances = new Float64Array(groupCount * nRepeats);
	for (let g = 0; g < groupCount; g += 1) {
		const unit = units[g]!;
		const original = unit.map((column) => rows.map((row) => row[column]!));
		const random = createRandom(((randomState | 0) ^ Math.imul(keys[g]! + 1, 0x9e3779b9)) | 0);
		try {
			for (let repeat = 0; repeat < nRepeats; repeat += 1) {
				throwIfAborted();
				const order = Array.from({ length: rowCount }, (_, index) => index);
				shuffle(order, random);
				for (let c = 0; c < unit.length; c += 1)
					for (let row = 0; row < rowCount; row += 1)
						rows[row]![unit[c]!] = original[c]![order[row]!]!;
				const permuted = evaluate();
				importances[g * nRepeats + repeat] =
					definition.direction === 'min'
						? permuted - baselineScore
						: baselineScore - permuted;
				await yieldToEventLoop();
			}
		} finally {
			for (let c = 0; c < unit.length; c += 1)
				for (let row = 0; row < rowCount; row += 1)
					rows[row]![unit[c]!] = original[c]![row]!;
		}
	}
	throwIfAborted();

	const importancesMean = new Float64Array(groupCount);
	const importancesStd = new Float64Array(groupCount);
	for (let column = 0; column < groupCount; column += 1) {
		let sum = 0;
		for (let repeat = 0; repeat < nRepeats; repeat += 1)
			sum += importances[column * nRepeats + repeat]!;
		const mean = sum / nRepeats;
		let squares = 0;
		for (let repeat = 0; repeat < nRepeats; repeat += 1) {
			const difference = importances[column * nRepeats + repeat]! - mean;
			squares += difference * difference;
		}
		importancesMean[column] = mean;
		importancesStd[column] = Math.sqrt(squares / nRepeats);
	}
	return {
		scoring,
		baselineScore,
		featureCount,
		groupCount,
		nRepeats,
		importancesMean,
		importancesStd,
		importances
	};
}
