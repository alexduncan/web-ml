import type { TuningScoring } from '../training/types';

/** Shared optimization direction and report mapping for built-in tuning scores. @internal */
export const SCORER_DEFINITIONS = {
	accuracy: { field: 'accuracy', direction: 'max', task: 'classification' },
	f1: { field: 'f1', direction: 'max', task: 'binary' },
	precision: { field: 'precision', direction: 'max', task: 'binary' },
	recall: { field: 'recall', direction: 'max', task: 'binary' },
	'true-negative-rate': { field: 'trueNegativeRate', direction: 'max', task: 'binary' },
	'false-positive-rate': { field: 'falsePositiveRate', direction: 'min', task: 'binary' },
	'false-negative-rate': { field: 'falseNegativeRate', direction: 'min', task: 'binary' },
	'f1-macro': { field: 'f1', direction: 'max', task: 'classification' },
	'precision-macro': { field: 'precision', direction: 'max', task: 'classification' },
	'recall-macro': { field: 'recall', direction: 'max', task: 'classification' },
	'balanced-accuracy': { field: 'recall', direction: 'max', task: 'classification' },
	'matthews-correlation': {
		field: 'matthewsCorrelation',
		direction: 'max',
		task: 'classification'
	},
	'log-loss': {
		field: 'logLoss',
		direction: 'min',
		task: 'classification',
		requires: 'probability'
	},
	'brier-score': {
		field: 'brierScore',
		direction: 'min',
		task: 'classification',
		requires: 'probability'
	},
	'roc-auc': { field: 'rocAuc', direction: 'max', task: 'classification', requires: 'ranking' },
	'average-precision': {
		field: 'averagePrecision',
		direction: 'max',
		task: 'classification',
		requires: 'ranking'
	},
	r2: { field: 'r2', direction: 'max', task: 'regression' },
	'explained-variance': { field: 'explainedVariance', direction: 'max', task: 'regression' },
	'mean-squared-error': { field: 'meanSquaredError', direction: 'min', task: 'regression' },
	'root-mean-squared-error': {
		field: 'rootMeanSquaredError',
		direction: 'min',
		task: 'regression'
	},
	'mean-absolute-error': { field: 'meanAbsoluteError', direction: 'min', task: 'regression' },
	'median-absolute-error': { field: 'medianAbsoluteError', direction: 'min', task: 'regression' },
	'mean-absolute-percentage-error': {
		field: 'meanAbsolutePercentageError',
		direction: 'min',
		task: 'regression'
	},
	'max-error': { field: 'maxError', direction: 'min', task: 'regression' },
	'mean-squared-log-error': {
		field: 'meanSquaredLogarithmicError',
		direction: 'min',
		task: 'regression'
	},
	'root-mean-squared-log-error': {
		field: 'rootMeanSquaredLogarithmicError',
		direction: 'min',
		task: 'regression'
	},
	'validation-inertia': { field: 'validationInertia', direction: 'min', task: 'clustering' },
	'reconstruction-error': { field: 'reconstructionError', direction: 'min', task: 'pca' }
} as const satisfies Record<
	TuningScoring,
	{
		readonly field: string;
		readonly direction: 'min' | 'max';
		readonly task: 'classification' | 'binary' | 'regression' | 'clustering' | 'pca';
		readonly requires?: 'probability' | 'ranking';
	}
>;

import type { ClassificationLabel } from '../types';
import { rankBinary } from './ranking';

/** Resolve scorer aliases for arithmetic. @internal */
export function canonicalScoring(scoring: TuningScoring): TuningScoring {
	return scoring === 'balanced-accuracy' ? 'recall-macro' : scoring;
}

/** Scalar classification selection without a dense confusion matrix. @internal */
export function selectSingleLabelScore(input: {
	readonly scoring: keyof typeof SCORER_DEFINITIONS;
	readonly classes: readonly ClassificationLabel[];
	readonly truth: readonly ClassificationLabel[];
	readonly predicted: readonly ClassificationLabel[];
	readonly probabilities?: Float64Array;
	readonly scores?: Float64Array;
	readonly positiveLabel?: ClassificationLabel;
	readonly unseenTruth?: boolean;
}): number {
	const { classes, truth, predicted, probabilities, scores } = input;
	const scoring = canonicalScoring(input.scoring);
	const n = truth.length,
		k = classes.length;
	if (!n || predicted.length !== n || !k) throw new Error('Invalid scoring shape.');
	const index = new Map(classes.map((label, i) => [label, i]));
	const actual = new Float64Array(k),
		guessed = new Float64Array(k),
		hits = new Float64Array(k);
	let correct = 0;
	for (let i = 0; i < n; i++) {
		const a = index.get(truth[i]!),
			p = index.get(predicted[i]!);
		if (a === undefined || p === undefined) throw new Error('Unknown scoring label.');
		actual[a]!++;
		guessed[p]!++;
		if (a === p) {
			hits[a]!++;
			correct++;
		}
	}
	if (scoring === 'accuracy') return correct / n;
	const div = (a: number, b: number) => (b === 0 ? 0 : a / b);
	const metric = (c: number) => {
		const tp = hits[c]!,
			fp = guessed[c]! - tp,
			fn = actual[c]! - tp,
			tn = n - tp - fp - fn;
		return {
			precision: div(tp, tp + fp),
			recall: div(tp, tp + fn),
			f1: div(2 * tp, 2 * tp + fp + fn),
			tnr: div(tn, tn + fp),
			fpr: div(fp, fp + tn),
			fnr: div(fn, fn + tp)
		};
	};
	const p = index.get(input.positiveLabel ?? classes[k - 1]!) ?? -1;
	if (
		[
			'f1',
			'precision',
			'recall',
			'true-negative-rate',
			'false-positive-rate',
			'false-negative-rate'
		].includes(scoring)
	) {
		if (p < 0) throw new Error('Unknown positive label.');
		const m = metric(p);
		return scoring === 'f1'
			? m.f1
			: scoring === 'precision'
				? m.precision
				: scoring === 'recall'
					? m.recall
					: scoring === 'true-negative-rate'
						? m.tnr
						: scoring === 'false-positive-rate'
							? m.fpr
							: m.fnr;
	}
	if (scoring === 'f1-macro' || scoring === 'precision-macro' || scoring === 'recall-macro') {
		let total = 0;
		for (let c = 0; c < k; c++) {
			const m = metric(c);
			total +=
				scoring === 'f1-macro'
					? m.f1
					: scoring === 'precision-macro'
						? m.precision
						: m.recall;
		}
		return total / k;
	}
	if (scoring === 'matthews-correlation') {
		let dot = 0,
			sumActual = 0,
			sumPredicted = 0;
		for (let c = 0; c < k; c++) {
			dot += actual[c]! * guessed[c]!;
			sumActual += actual[c]! ** 2;
			sumPredicted += guessed[c]! ** 2;
		}
		return div(correct * n - dot, Math.sqrt((n * n - sumActual) * (n * n - sumPredicted)));
	}
	if (input.unseenTruth) throw new Error('unseen-validation-labels');
	if (scoring === 'log-loss' || scoring === 'brier-score') {
		if (!probabilities || probabilities.length !== n * k)
			throw new Error('probabilities-unavailable');
		let total = 0;
		for (let row = 0; row < n; row++) {
			const a = index.get(truth[row]!)!;
			if (scoring === 'log-loss')
				total -= Math.log(
					Math.max(1e-15, Math.min(1 - 1e-15, probabilities[row * k + a]!))
				);
			else if (k === 2) {
				const delta = probabilities[row * k + p]! - Number(a === p);
				total += delta * delta;
			} else
				for (let c = 0; c < k; c++) {
					const delta = probabilities[row * k + c]! - Number(a === c);
					total += delta * delta;
				}
		}
		return total / n;
	}
	if (scoring === 'roc-auc' || scoring === 'average-precision') {
		if (!probabilities && !scores) throw new Error('probabilities-unavailable');
		const columns = k === 2 ? [p] : Array.from({ length: k }, (_, i) => i);
		let total = 0,
			count = 0;
		for (const c of columns) {
			const binary = new Uint8Array(n),
				values = new Float64Array(n);
			for (let row = 0; row < n; row++) {
				binary[row] = Number(truth[row] === classes[c]);
				values[row] = k === 2 && scores ? scores[row]! : probabilities![row * k + c]!;
			}
			const ranking = rankBinary(binary, values),
				value = scoring === 'roc-auc' ? ranking.auc : ranking.ap;
			if (value !== undefined) {
				total += value;
				count++;
			}
		}
		if (!count) throw new Error('undefined-for-validation-classes');
		return total / count;
	}
	throw new Error(`Unsupported classification scorer: ${scoring}`);
}
