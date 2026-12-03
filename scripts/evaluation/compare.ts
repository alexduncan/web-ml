import {
	accuracyScore,
	f1Score,
	meanAbsoluteError,
	rootMeanSquaredError,
	r2Score,
	logLoss,
	rocAucScore,
	bayesianCorrelatedTTest,
	correctedResampledTTest
} from '../../src/metrics';
import type { Diagnostic, Label, SubgroupMetricRow } from './manifest';
export {
	accuracyScore,
	f1Score,
	meanAbsoluteError,
	rootMeanSquaredError,
	r2Score,
	logLoss,
	rocAucScore
};
export const DIAGNOSTIC_POLICY_ID = 'diagnostic-v1';
export const diagnosticThresholds: Readonly<Record<string, number>> = {
	balanced_accuracy: 0.02,
	macro_f1: 0.02,
	accuracy: 0.02,
	r2: 0.05,
	normalized_mae: 0.05,
	normalized_rmse: 0.05,
	normalized_inertia: 0.05,
	normalized_reconstruction_rmse: 0.05
};
export function balancedAccuracyScore(
	actual: readonly Label[],
	predicted: readonly Label[]
): number {
	if (!actual.length || actual.length !== predicted.length)
		throw new Error('Invalid label vectors');
	const labels = [...new Set(actual)];
	let sum = 0;
	for (const label of labels) {
		let n = 0,
			hit = 0;
		for (let i = 0; i < actual.length; i++)
			if (actual[i] === label) {
				n++;
				if (predicted[i] === label) hit++;
			}
		sum += hit / n;
	}
	return sum / labels.length;
}
export function majorityBaseline(targets: readonly Label[], count: number): Label[] {
	if (!targets.length || !Number.isSafeInteger(count) || count < 0)
		throw new Error('Invalid baseline inputs');
	const counts = new Map<Label, number>();
	for (const label of targets) counts.set(label, (counts.get(label) ?? 0) + 1);
	let best = targets[0]!,
		max = 0;
	for (const [label, n] of counts)
		if (n > max) {
			best = label;
			max = n;
		}
	return Array.from({ length: count }, () => best);
}
export function meanBaseline(targets: ArrayLike<number>, count: number): Float64Array {
	if (!targets.length || !Number.isSafeInteger(count) || count < 0)
		throw new Error('Invalid baseline inputs');
	let sum = 0;
	for (let i = 0; i < targets.length; i++) {
		if (!Number.isFinite(targets[i]!)) throw new Error('Non-finite target');
		sum += targets[i]!;
	}
	return new Float64Array(count).fill(sum / targets.length);
}
export function predictionAgreement(a: readonly Label[], b: readonly Label[]): number {
	if (!a.length || a.length !== b.length) throw new Error('Invalid prediction vectors');
	return a.reduce<number>((sum, x, i) => sum + Number(x === b[i]), 0) / a.length;
}
export function probabilityDistance(
	a: ArrayLike<number>,
	b: ArrayLike<number>
): { mean: number; max: number } {
	if (!a.length || a.length !== b.length) throw new Error('Invalid probability vectors');
	let sum = 0,
		max = 0;
	for (let i = 0; i < a.length; i++) {
		const difference = Math.abs(a[i]! - b[i]!);
		if (!Number.isFinite(difference)) throw new Error('Non-finite probability');
		sum += difference;
		max = Math.max(max, difference);
	}
	return { mean: sum / a.length, max };
}
export function groupWarnings(
	metric: string,
	summary: ReturnType<typeof pairedSummary>,
	agreement?: number,
	maxProbabilityDistance?: number
): string[] {
	if (summary.status !== 'complete') return [];
	const warnings: string[] = [],
		threshold = diagnosticThresholds[metric];
	if (threshold !== undefined && summary.mean !== null && Math.abs(summary.mean) > threshold)
		warnings.push(`${metric} mean difference exceeds ${threshold}`);
	if (agreement !== undefined && agreement < 0.95)
		warnings.push('Prediction agreement below 0.95');
	if (maxProbabilityDistance !== undefined && maxProbabilityDistance > 0.05)
		warnings.push('Maximum probability distance exceeds 0.05');
	return warnings;
}
function quantile(sorted: readonly number[], p: number): number {
	const pos = (sorted.length - 1) * p,
		lo = Math.floor(pos),
		hi = Math.ceil(pos);
	return sorted[lo]! + (sorted[hi]! - sorted[lo]!) * (pos - lo);
}
export function residualDiagnostics(actual: ArrayLike<number>, predicted: ArrayLike<number>) {
	if (!actual.length || actual.length !== predicted.length)
		throw new Error('Invalid residual vectors');
	const values = Array.from({ length: actual.length }, (_, i) => {
		const v = actual[i]! - predicted[i]!;
		if (!Number.isFinite(v)) throw new Error('Non-finite residual');
		return v;
	}).sort((a, b) => a - b);
	const mean = values.reduce((a, b) => a + b, 0) / values.length;
	return {
		count: values.length,
		mean,
		sd: Math.sqrt(
			values.reduce((s, x) => s + (x - mean) ** 2, 0) / Math.max(1, values.length - 1)
		),
		min: values[0]!,
		max: values.at(-1)!,
		median: quantile(values, 0.5)
	};
}
export interface Pair {
	id: string;
	web: number | null;
	sklearn: number | null;
	n_train: number;
	n_test: number;
	status: string;
}
export interface PairGroup {
	design_sha256: string;
	model_id: string;
	dataset_sha256: string;
	mapping_id: string;
	metric: string;
	preprocessing: string;
}
export function pairedSummary(
	pairs: readonly Pair[],
	rope: number,
	group: PairGroup = {
		design_sha256: '',
		model_id: '',
		dataset_sha256: '',
		mapping_id: '',
		metric: '',
		preprocessing: ''
	}
) {
	if (!Number.isFinite(rope) || rope < 0) throw new Error('Invalid rope');
	const excluded = pairs.filter(
		(p) =>
			!['pass', 'warn'].includes(p.status) ||
			p.web === null ||
			p.sklearn === null ||
			!Number.isFinite(p.web) ||
			!Number.isFinite(p.sklearn) ||
			p.n_train <= 0 ||
			p.n_test <= 0
	);
	const valid = pairs.filter((p) => !excluded.includes(p));
	const differences = valid.map((p) => p.web! - p.sklearn!).sort((a, b) => a - b);
	const mean = differences.length
		? differences.reduce((a, b) => a + b, 0) / differences.length
		: null;
	const fraction = valid.length
		? valid.reduce((a, p) => a + p.n_test / (p.n_train + p.n_test), 0) / valid.length
		: null;
	const complete = !excluded.length && valid.length === pairs.length;
	const inference = complete && valid.length >= 2 && fraction !== null;
	const a = valid.map((p) => p.web!),
		b = valid.map((p) => p.sklearn!);
	const correctedRaw = inference
		? correctedResampledTTest(a, b, { testFraction: fraction, alternative: 'two-sided' })
		: null;
	const corrected = correctedRaw
		? {
				...correctedRaw,
				statistic:
					correctedRaw.statistic === Infinity
						? ('positive-infinity' as const)
						: correctedRaw.statistic === -Infinity
							? ('negative-infinity' as const)
							: correctedRaw.statistic
			}
		: null;
	return {
		group,
		expected_pairs: pairs.length,
		observed_pairs: valid.length,
		excluded_case_ids: excluded.map((p) => p.id),
		status: !complete
			? ('incomplete' as const)
			: valid.length < 2
				? ('not-defined' as const)
				: ('complete' as const),
		diagnostics: [] as Diagnostic[],
		mean,
		sd:
			mean === null
				? null
				: Math.sqrt(
						differences.reduce((s, x) => s + (x - mean) ** 2, 0) /
							Math.max(1, differences.length - 1)
					),
		median: differences.length ? quantile(differences, 0.5) : null,
		q1: differences.length ? quantile(differences, 0.25) : null,
		q3: differences.length ? quantile(differences, 0.75) : null,
		min: differences[0] ?? null,
		max: differences.at(-1) ?? null,
		rope,
		test_fraction: fraction,
		test_fraction_approximation:
			new Set(valid.map((p) => p.n_test / (p.n_train + p.n_test))).size > 1,
		corrected,
		bayesian: inference ? bayesianCorrelatedTTest(a, b, { rope, testFraction: fraction }) : null
	};
}
export function subgroupMetrics(
	attribute: string,
	groups: readonly string[],
	actual: readonly Label[],
	predicted: readonly Label[],
	positive: Label,
	implementation: 'web-ml' | 'scikit-learn',
	threshold: number
): SubgroupMetricRow[] {
	if (
		!actual.length ||
		actual.length !== predicted.length ||
		actual.length !== groups.length ||
		!Number.isFinite(threshold)
	)
		throw new Error('Invalid subgroup inputs');
	return [...new Set(groups)].sort().map((value) => {
		let tp = 0,
			fp = 0,
			tn = 0,
			fn = 0;
		for (let i = 0; i < groups.length; i++)
			if (groups[i] === value) {
				if (actual[i] === positive) {
					if (predicted[i] === positive) tp++;
					else fn++;
				} else if (predicted[i] === positive) fp++;
				else tn++;
			}
		const count = tp + fp + tn + fn,
			pos = tp + fn,
			neg = fp + tn;
		return {
			attribute,
			value,
			implementation,
			count,
			positive_label: positive,
			threshold,
			tp,
			fp,
			tn,
			fn,
			ppr: count ? (tp + fp) / count : null,
			tpr: pos ? tp / pos : null,
			fpr: neg ? fp / neg : null,
			ppr_denominator: count,
			tpr_denominator: pos,
			fpr_denominator: neg,
			reason: !pos || !neg ? 'Zero denominator' : null,
			caveat: 'Descriptive statistics are not a fairness assessment.'
		};
	});
}
